"""KL2 (= XT8, Suite K): boundary head "a team change happens within +-1 s" -> time-varying H<->A switch cost.

Stages (all cached per match under out/explore/kl2/; run in order, each resumes):
    OMP_NUM_THREADS=2 systemd-run --user --scope -q -p MemoryMax=2000M -p MemorySwapMax=0 \
        uv run python scripts/explore/kl2_boundary.py feats    # training rows per match (1 in 5 frames)
    ... kl2_boundary.py predict                                # LOMO boundary probabilities + AUC / AP
    ... kl2_boundary.py sanity                                 # beta = 0 vs viterbi3
    ... kl2_boundary.py grid                                   # beta in {0, .5, 1, 2} on all 12 matches
    ... kl2_boundary.py report

y(t) = 1 if a provider H<->A change (direct or across D; new-team onset from kd1.change_points on gt_fill)
lies within +-25 frames of t; trained / scored on live frames (gt_fill in H/A) only.
Decoder: the kd2 k=1 graph (= viterbi3), H<->A switch edges get log g(t), g = clip(exp(beta (logit b - c)), .05, 20),
c = logit(training base rate). Everything else (D chain, stay prob, emissions, two passes) unchanged.
"""
import ctypes
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

import kd2_common as kc  # noqa: E402
import kd2_erlang as ke  # noqa: E402
import kd1_durations as k1  # noqa: E402
from common import pm  # noqa: E402

OUT = os.path.join(kc.ROOT, "out", "explore", "kl2")
FPS = 25
HALF = FPS  # +-1 s
BETAS = (0.0, 0.5, 1.0, 2.0)
ALL = kc.TUNE + kc.DFL_TEST + kc.METRICA
DFL7 = kc.TUNE + kc.DFL_TEST
T0 = time.time()


def log(m):
    print(f"[{time.time() - T0:7.1f}s] {m}", flush=True)


def lg(p):
    p = np.clip(p.astype(np.float64), 1e-5, 1 - 1e-5)
    return np.log(p / (1 - p))


# ------------------------------------------------------------------ C Viterbi with per-frame switch gain
C_SRC = r"""
#include <stdint.h>
#include <stdlib.h>
#include <math.h>
void viterbi_tv(int n, int S, const double *e, const int *cls, const int *ptr, const int *src,
                const double *lp, const int8_t *sw, const double *lgain, const double *init,
                int16_t *bp, int *path) {
    double *v = malloc(S * sizeof(double)), *w = malloc(S * sizeof(double)), *t;
    for (int s = 0; s < S; s++) v[s] = init[s] + e[(size_t)cls[s] * n];
    for (int i = 1; i < n; i++) {
        double gi = lgain[i];
        for (int s = 0; s < S; s++) {
            double best = -INFINITY; int arg = 0;
            for (int j = ptr[s]; j < ptr[s + 1]; j++) {
                double c = v[src[j]] + lp[j] + (sw[j] ? gi : 0.0);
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
_LIB = None


def _lib():
    global _LIB
    if _LIB is None:
        so, c = os.path.join(OUT, "viterbi_tv.so"), os.path.join(OUT, "viterbi_tv.c")
        if not os.path.exists(so):
            open(c, "w").write(C_SRC)
            subprocess.check_call(["gcc", "-O2", "-shared", "-fPIC", "-o", so, c, "-lm"])
        _LIB = ctypes.CDLL(so)
        _LIB.viterbi_tv.argtypes = [ctypes.c_int, ctypes.c_int] + [ctypes.c_void_p] * 10
    return _LIB


def switch_flags(g):
    dst = np.repeat(np.arange(g.S), np.diff(g.ptr))
    return ((dst < 2) & (g.src < 2) & (dst != g.src)).astype(np.int8)


def run_tv(g, sw, e, lgain):
    n = e.shape[1]
    bp = np.empty((n, g.S), np.int16)
    path = np.empty(n, np.int32)
    lgain = np.ascontiguousarray(lgain, np.float64)
    _lib().viterbi_tv(n, g.S, e.ctypes.data, g.cls_a.ctypes.data, g.ptr.ctypes.data, g.src.ctypes.data,
                      g.lp.ctypes.data, sw.ctypes.data, lgain.ctypes.data, g.init_a.ctypes.data,
                      bp.ctypes.data, path.ctypes.data)
    return g.cls_a[path].astype(np.int8)


def decode_tv(g, sw, p_team, p_dead, prior, periods, vis, ball_out, lgain):
    """kd2_common.decode_graph with the time-varying switch gain (log, length n)."""
    import pandas as pd
    from deadlib import extend_only
    import make_submission as ms
    out = vis & ball_out
    s_ = pd.Series(out)
    out &= s_.groupby(s_.ne(s_.shift()).cumsum()).transform("size").values >= FPS // 2
    pred = np.full(len(vis), 3, np.int8)
    for a, b in periods:
        args = (p_team[a:b], p_dead[a:b], prior, ms.PRIOR_D)
        kw = dict(temp_t=kc.TEMP, temp_d=ms.D_PARAMS["temp_d"], bias=ms.D_PARAMS["bias"])
        first = run_tv(g, sw, kc.emissions(*args, force_dead=None, **kw), lgain[a:b])
        force = extend_only(out[a:b], first == 2, 5 * FPS)
        pred[a:b] = run_tv(g, sw, kc.emissions(*args, force_dead=force, **kw), lgain[a:b])
    return pred


# ------------------------------------------------------------------ inputs per match
def load_inputs(key):
    """ctx (kd2 context) + raw feature arrays + per-unit ball visibility used by the emission."""
    ctx = kc.get_ctx(key)
    if key.startswith("M"):
        gid = int(key[1:])
        z = np.load(os.path.join(kc.OUT, f"metrica_prep_{gid}.npz"))
        pf = z["pf"].astype(np.float64)
        lb = lg(z["pv"]) - lg(z["pf"]) + lg(np.float64(z["prior"]))
        f = np.load(os.path.join(kc.ROOT, "out", "explore", "exp068", "metrica", f"feat_deg_{gid}.npz"))
        bvis = [np.asarray(u["vis"], bool) for u in ctx["units"]]
    else:
        D = os.path.join(kc.ROOT, "out", "explore", "exp068", "dfl")
        lz = np.load(os.path.join(D, f"lomo_{key}.npz"))
        pz = np.load(os.path.join(D, f"probs_{key}.npz"))
        pf = lz["p_free_v7deg"].astype(np.float64)
        lb = lg(lz["p_ball_v7deg"])
        f = np.load(os.path.join(D, f"feat_{key}.npz"))
        nat = pz["native"].astype(bool)
        bvis = [np.asarray(u["vis"], bool) & nat for u in ctx["units"]]
    names_f = [str(s) for s in f["names_free"]]
    fcols = [i for i, s in enumerate(names_f) if s.endswith("_diff")]
    return dict(ctx=ctx, pf=pf, lb=lb, Xb=f["X_ball"].astype(np.float32), Xf=f["X_free"][:, fcols].astype(np.float32),
                bvis=bvis, nfree=len(fcols))


def shift(A, k):
    n = len(A)
    idx = np.clip(np.arange(n) + k, 0, n - 1)
    return A[idx] - A


def build_unit(inp, u, bvis):
    """Feature matrix (n, F) float32 for one donor-mask unit. Ball-derived columns are NaN where the ball is not visible."""
    pt = lg(u["pt"])
    lf = lg(inp["pf"])
    lb = np.where(bvis, inp["lb"], np.nan)
    ld = lg(inp["ctx"]["pdead"])
    E = np.stack([lf, lb, pt, ld], 1)
    n = len(pt)
    cols = [E, bvis[:, None].astype(np.float64)]
    for k in (-50, -25, -10, 10, 25, 50):
        cols.append(shift(E, k))
    cs = np.concatenate(([0.0], np.cumsum(pt)))
    cs2 = np.concatenate(([0.0], np.cumsum(pt ** 2)))
    i = np.arange(n)
    lo, hi = np.clip(i - 25, 0, n), np.clip(i + 26, 0, n)
    m = (cs[hi] - cs[lo]) / (hi - lo)
    cols.append(np.sqrt(np.maximum((cs2[hi] - cs2[lo]) / (hi - lo) - m ** 2, 0))[:, None])
    cols.append(np.abs(pt)[:, None])
    Xb = np.where(bvis[:, None], inp["Xb"], np.nan)
    Xf = inp["Xf"]
    parts = [np.concatenate(cols, 1).astype(np.float32), Xb, Xf]
    for k in (-25, 25):
        parts.append(shift(Xb, k))
        parts.append(shift(Xf, k))
    return np.concatenate(parts, 1).astype(np.float32)


def target(ctx):
    cps = k1.change_points(k1.runs_of(ctx["gt_fill"], ctx["periods"]))
    n = len(ctx["gt_fill"])
    y = np.zeros(n, bool)
    for c in cps:
        y[max(c - HALF, 0):c + HALF + 1] = True
    live = np.isin(ctx["gt_fill"], (pm.H, pm.A))
    return y, live, cps


# ------------------------------------------------------------------ stages
def stage_feats():
    for key in ALL:
        path = os.path.join(OUT, f"tr_{key}.npz")
        if os.path.exists(path):
            continue
        inp = load_inputs(key)
        ctx = inp["ctx"]
        y, live, _ = target(ctx)
        Xs, ys = [], []
        for k, u in enumerate(ctx["units"]):
            X = build_unit(inp, u, inp["bvis"][k])
            sel = np.flatnonzero(live & (np.arange(len(y)) % 20 == 5 * k))  # 1 in 5 overall, mask cycled
            Xs.append(X[sel])
            ys.append(np.stack([y[sel], inp["bvis"][k][sel]], 1))
        np.savez(path, X=np.concatenate(Xs), y=np.concatenate(ys).astype(np.int8))
        log(f"feats {key}: {sum(len(a) for a in ys)} rows, {Xs[0].shape[1]} cols, pos rate {np.concatenate(ys)[:, 0].mean():.3f}")
        del inp, ctx, Xs


def fit(train_keys):
    from sklearn.ensemble import HistGradientBoostingClassifier
    X = np.concatenate([np.load(os.path.join(OUT, f"tr_{k}.npz"))["X"] for k in train_keys])
    y = np.concatenate([np.load(os.path.join(OUT, f"tr_{k}.npz"))["y"][:, 0] for k in train_keys])
    clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.06, max_leaf_nodes=31, min_samples_leaf=100,
                                         l2_regularization=1.0, early_stopping=False, random_state=0)
    clf.fit(X, y)
    return clf, float(y.mean())


def stage_predict():
    from sklearn.metrics import average_precision_score, roc_auc_score
    stats = {}
    for key in ALL:
        path = os.path.join(OUT, f"b_{key}.npz")
        if os.path.exists(path):
            continue
        train = [k for k in DFL7 if k != key]  # Metrica: all 7 DFL (the same columns, checked: 54 ball / diff-free cols)
        clf, rate = fit(train)
        inp = load_inputs(key)
        ctx = inp["ctx"]
        y, live, _ = target(ctx)
        B, yy, vv = [], [], []
        for k, u in enumerate(ctx["units"]):
            X = build_unit(inp, u, inp["bvis"][k])
            b = clf.predict_proba(X)[:, 1].astype(np.float32)
            B.append(b)
            yy.append(y[live])
            vv.append(inp["bvis"][k][live])
        B = np.stack(B)
        np.savez(path, b=B, rate=rate)
        yy, vv, bl = np.concatenate(yy), np.concatenate(vv), np.concatenate([B[k][live] for k in range(len(B))])
        st = dict(rate=rate, pos=float(yy.mean()))
        for nm, sel in (("all", np.ones_like(vv)), ("vis", vv), ("novis", ~vv)):
            st[f"auc_{nm}"] = float(roc_auc_score(yy[sel], bl[sel]))
            st[f"ap_{nm}"] = float(average_precision_score(yy[sel], bl[sel]))
            st[f"pos_{nm}"] = float(yy[sel].mean())
        stats[key] = st
        json.dump(st, open(os.path.join(OUT, f"bstats_{key}.json"), "w"))
        log(f"predict {key}: " + " ".join(f"{a}={b:.3f}" for a, b in st.items()))
        del clf, inp, ctx, X


def lgain_of(b, rate, beta):
    c = np.log(rate / (1 - rate))
    g = np.clip(np.exp(beta * (lg(b) - c)), 0.05, 20.0)
    return np.log(g)


def eval_beta(key, beta, graph, sw, ctx_store, rate_override=None):
    path = os.path.join(OUT, f"eval_b{beta}_{key}.json")
    if os.path.exists(path):
        return json.load(open(path))
    if key not in ctx_store:
        ctx_store.clear()
        ctx_store[key] = kc.get_ctx(key)
    ctx = ctx_store[key]
    bz = np.load(os.path.join(OUT, f"b_{key}.npz"))
    cps = k1.change_points(k1.runs_of(ctx["gt_fill"], ctx["periods"]))
    rows = []
    for k, u in enumerate(ctx["units"]):
        gain = lgain_of(bz["b"][k], float(bz["rate"]), beta)
        pred = decode_tv(graph, sw, u["pt"], ctx["pdead"], ctx["prior"], ctx["periods"], u["vis"], ctx["ball_out"], gain)
        rows.append(kc.metrics(ctx, pred, cps))
    agg = {m: float(np.nanmean([r[m] for r in rows])) for m in rows[0] if m not in ("n_long", "n_chg")}
    agg["n_long"] = int(sum(r["n_long"] for r in rows))
    agg["n_chg"] = int(sum(r["n_chg"] for r in rows))
    json.dump(agg, open(path, "w"))
    return agg


def stage_sanity():
    g = ke.erlang_graph(1, 1.0)
    sw = switch_flags(g)
    log(f"switch edges flagged: {int(sw.sum())} (expect 2)")
    for key in ("J03WMX", "M1"):
        ctx = kc.get_ctx(key)
        u = ctx["units"][0]
        a = kc.decode_v3(u["pt"], ctx["pdead"], ctx["prior"], ctx["periods"], u["vis"], ctx["ball_out"])
        z = np.zeros(len(a))
        b = decode_tv(g, sw, u["pt"], ctx["pdead"], ctx["prior"], ctx["periods"], u["vis"], ctx["ball_out"], z)
        log(f"{key}: frames differing viterbi3 vs tv(beta=0) on mask 0: {int((a != b).sum())}/{len(a)}")


def stage_grid():
    g = ke.erlang_graph(1, 1.0)
    sw = switch_flags(g)
    store = {}
    for key in ALL:
        for beta in BETAS:
            r = eval_beta(key, beta, g, sw, store)
            log(f"{key} beta={beta}: sf1={r['sf1']:.4f} ppm={r['poss_pm']:.2f}")


def stage_report():
    import pandas as pd
    R = {(k, b): json.load(open(os.path.join(OUT, f"eval_b{b}_{k}.json"))) for k in ALL for b in BETAS}
    groups = dict(tune=kc.TUNE, dfl_test=kc.DFL_TEST, metrica=kc.METRICA, oos5=kc.DFL_TEST + kc.METRICA, dfl7=DFL7)
    print("mean spellF1 per group and beta")
    for b in BETAS:
        print(f"beta {b}: " + "  ".join(f"{gn} {np.mean([R[(k, b)]['sf1'] for k in ks]):.4f}" for gn, ks in groups.items()))
    tune_mean = {b: np.mean([R[(k, b)]["sf1"] for k in kc.TUNE]) for b in BETAS}
    best = max(tune_mean, key=tune_mean.get)
    print(f"chosen beta (max mean tune spellF1): {best}")
    print("\nper match: v7deg(beta0) vs KL2(beta*)")
    for k in ALL:
        a, c = R[(k, 0.0)]["sf1"], R[(k, best)]["sf1"]
        print(f"{k}: {a:.4f} -> {c:.4f}  d={c - a:+.4f}")
    oos = kc.DFL_TEST + kc.METRICA
    d = np.array([R[(k, best)]["sf1"] - R[(k, 0.0)]["sf1"] for k in oos])
    dm = lambda ks: np.mean([R[(k, best)]["sf1"] - R[(k, 0.0)]["sf1"] for k in ks])
    print(f"oos5 mean delta {d.mean():+.4f}, wins {int((d > 0).sum())}/5, dfl_test delta {dm(kc.DFL_TEST):+.4f}, metrica delta {dm(kc.METRICA):+.4f}")
    print(f"all-7 DFL delta (IN-SAMPLE for tune): {dm(DFL7):+.4f}")
    print("\nsecondary (mean over matches; fusion pooled)")
    for gn, ks in groups.items():
        for b in (0.0, best):
            r = [R[(k, b)] for k in ks]
            fl, fc = sum(x["n_long"] for x in r), sum(x["n_chg"] for x in r)
            print(f"{gn} beta {b}: ppm {np.mean([x['poss_pm'] for x in r]):.3f} rec<2 {np.nanmean([x['rec_lt2'] for x in r]):.3f} "
                  f"2-5 {np.nanmean([x['rec_2to5'] for x in r]):.3f} >=5 {np.nanmean([x['rec_ge5'] for x in r]):.3f} "
                  f"fusion {100 * fc / max(fl, 1):.1f}% ({fc}/{fl})")
    print("\nall betas on oos5 (mean delta vs beta0 / wins):")
    for b in BETAS:
        d = np.array([R[(k, b)]["sf1"] - R[(k, 0.0)]["sf1"] for k in oos])
        print(f"beta {b}: {d.mean():+.4f} wins {int((d > 0).sum())}/5")
    print("\nboundary stats:")
    for k in ALL:
        s = json.load(open(os.path.join(OUT, f"bstats_{k}.json")))
        print(k, " ".join(f"{a}={v:.3f}" for a, v in s.items() if a.startswith(("auc", "ap", "pos_all"))))


if __name__ == "__main__":
    {"feats": stage_feats, "predict": stage_predict, "sanity": stage_sanity, "grid": stage_grid,
     "report": stage_report}[sys.argv[1]]()
