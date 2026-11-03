"""KI2 (part 1): impute the players hidden by the camera-like truncation, from the degraded data only.

Hidden players are the NaN slots of the degraded arrays (deadlib.truncate_like, exp-068 seeds 1000+i) that
sit INSIDE the on-pitch span of their slot: a slot seen at frame p (last seen) and at frame q (next seen),
same period, p < t < q. Slots with no seen frame before or after t in the period (kick-off, substitutions,
long hidden stretches at the ends of a half) are never imputed: the degraded data cannot tell "hidden" from
"off the pitch" there. The truth (smoothed full players, exp-057 smoothing) is used only as the target of
training rows and for the position-error evaluation; never as an input.

Method A (no learning). For a hidden frame t with a = (t-p)/25 s, b = (q-t)/25 s:
  gap q-p <= 10 s : linear interpolation between the last-seen and next-seen positions.
  gap  > 10 s     : dead reckoning from both sides with the last/next visible velocity (over the last/next
                    1 s, zero if none), damped with tau = 2 s:
                      F = x_p + v_p tau (1 - exp(-a/tau)),  B = x_q - v_q tau (1 - exp(-b/tau))
                      D = b/(a+b) F + a/(a+b) B
                    then blended toward the formation template with weight w = 1 - exp(-min(a,b)/5 s):
                      T = c_team(t) + m_j,  m_j = mean over the player's visible frames in the 5 min before p
                      (the 5 min after q if none) of (x_j - c_team), c_team = visible centroid of his team.
                    out = (1-w) D + w T (D if no template).

Method B (learned, CPU). HistGradientBoostingRegressor per coordinate predicting the residual truth - A from
features built only from the degraded data: a, b, gap; team; last/next seen positions and velocities; A;
template T and m_j; his mean residual over the whole period (role proxy); own-team and opponent centroid,
spread, visible count; centroid of all visible players (play location). The ball is NOT used (the constraint
of this experiment: players only). Trained leave-one-match-out: the imputer used on match g is fitted on the
rows of the other 6 matches (seeds 1000+i and 5000+i, every 5th frame, truth-hidden rows only).

Stages (one process per call; all outputs in out/explore/ki2/):
    python scripts/explore/ki2_impute.py rows              training rows for the 7 matches (both seeds)
    python scripts/explore/ki2_impute.py fit               one cross-fitted imputer per match (joblib)
    python scripts/explore/ki2_impute.py impute M GID      M in {A, B}: imputed degraded array (seed 1000+i)
    python scripts/explore/ki2_impute.py poserr            position error of A, B and hold-last on hidden players
Only aggregates are printed.
"""
import gc
import json
import os
import resource
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "scripts", "explore"))
sys.path.insert(0, os.path.join(ROOT, "src"))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import HistGradientBoostingRegressor  # noqa: E402

import dfl_lib  # noqa: E402
import exp057_dfl_inputs as e57  # noqa: E402
from deadlib import truncate_like  # noqa: E402
from exp026_v5 import barath_inputs  # noqa: E402

GIDS = dfl_lib.MATCHES
OUT = os.path.join(ROOT, "out", "explore", "ki2")
IMP_DIR = os.path.join(OUT, "imp")
BLOCK = 250          # frames, as exp-068
FPS = 25
TAU = 2.0            # s, damping of the velocity extrapolation
SHORT_GAP = 10.0     # s, interpolation regime
TMPL_WIN = 5 * 60 * FPS  # frames (5 min)
W_TAU = 5.0          # s, template blend time constant
TRAIN_STEP = 5       # every 5th frame for training rows
T0 = time.time()

FEATURES = ["a_s", "b_s", "gap_s", "team", "xp", "yp", "xq", "yq", "vxp", "vyp", "vxq", "vyq", "xA", "yA",
            "Tx", "Ty", "mx5", "my5", "mxP", "myP", "own_cx", "own_cy", "own_sx", "own_sy", "own_n",
            "opp_cx", "opp_cy", "opp_sx", "opp_sy", "opp_n", "all_cx", "all_cy", "all_sx", "all_sy", "all_n"]


def log(msg):
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def peak_rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def gid_index(gid):
    return GIDS.index(gid)


def load_truth(gid):
    """Smoothed full players (the exp-068 truth), team, period. Never fed to an imputer as an input."""
    g = dfl_lib.load_game(gid)
    return dict(xy_s=e57.smooth_players(g.xy), team=np.asarray(g.team).astype(np.int8),
                period=np.asarray(g.period))


def degrade(truth, seed):
    """Same call as exp068_dfl_degraded.match: deadlib.truncate_like with rng = default_rng(seed)."""
    _, counts = barath_inputs()
    rng = np.random.default_rng(seed)
    return truncate_like(truth["xy_s"], np.asarray(counts), block=BLOCK, rng=rng)


# ----------------------------------------------------------------------------- context
def _stats(xy, seen, mask_slots):
    """Per frame: mean x, mean y, std x, std y, count of the seen slots selected by mask_slots (S,) bool."""
    m = seen & mask_slots[None, :]
    n = m.sum(1).astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        x = np.where(m, xy[..., 0], 0.0).astype(np.float64)
        y = np.where(m, xy[..., 1], 0.0).astype(np.float64)
        mx, my = x.sum(1) / n, y.sum(1) / n
        sx = np.sqrt(np.maximum((x ** 2).sum(1) / n - mx ** 2, 0.0))
        sy = np.sqrt(np.maximum((y ** 2).sum(1) / n - my ** 2, 0.0))
    return np.stack([mx, my, sx, sy, n], 1)  # (N, 5), NaN where n == 0


def build_context(xy, team, period):
    """Everything the methods need, computed from the degraded array xy (N, S, 2) only."""
    N, S, _ = xy.shape
    seen = np.isfinite(xy[..., 0])
    idx = np.arange(N, dtype=np.int64)[:, None]
    pv = np.maximum.accumulate(np.where(seen, idx, -1), axis=0)          # last seen <= t (-1 none)
    nx = np.minimum.accumulate(np.where(seen, idx, N)[::-1], axis=0)[::-1]  # first seen >= t (N none)
    per = np.asarray(period)
    change = np.r_[True, per[1:] != per[:-1]]
    starts = np.flatnonzero(change)
    ends = np.r_[starts[1:], N] - 1
    seg = np.cumsum(change) - 1
    pstart = starts[seg].astype(np.int64)
    pend = ends[seg].astype(np.int64)
    in_play = np.isin(per, (1, 2))

    team = np.asarray(team).astype(np.int8)
    st0 = _stats(xy, seen, team == 0)
    st1 = _stats(xy, seen, team == 1)
    sta = _stats(xy, seen, np.ones(S, bool))
    # centroid of the own team of each slot, falling back to the centroid of all visible players
    cen = []
    for st in (st0, st1):
        cen.append(np.where(np.isfinite(st[:, :1]), st[:, :2], sta[:, :2]))
    c_own = np.where((team == 0)[None, :, None], cen[0][:, None, :], cen[1][:, None, :])  # (N, S, 2)
    R = np.where(seen[..., None], xy.astype(np.float64) - c_own, 0.0)
    CR = np.zeros((N + 1, S, 2), np.float64)
    CR[1:] = np.cumsum(R, 0)
    del R
    CN = np.zeros((N + 1, S), np.int64)
    CN[1:] = np.cumsum(seen, 0)
    cand = (~seen) & in_play[:, None] & (pv >= 0) & (pv >= pstart[:, None]) & (nx < N) & (nx <= pend[:, None])
    t_idx, j_idx = np.nonzero(cand)
    return dict(xy=xy, seen=seen, pv=pv, nx=nx, pstart=pstart, pend=pend, team=team, st=[st0, st1, sta],
                c_own=c_own, CR=CR, CN=CN, t=t_idx.astype(np.int64), j=j_idx.astype(np.int64), N=N)


# ----------------------------------------------------------------------------- quantities per hidden frame
def quantities(ctx, t, j):
    """Method A prediction, the template and the features for hidden frames (t, j), arrays of length M."""
    xy, pv, nx, N = ctx["xy"], ctx["pv"], ctx["nx"], ctx["N"]
    ps, pe = ctx["pstart"][t], ctx["pend"][t]
    p = pv[t, j]
    q = nx[t, j]
    a = (t - p) / FPS
    b = (q - t) / FPS
    gap = (q - p) / FPS
    xp = xy[p, j].astype(np.float64)
    xq = xy[q, j].astype(np.float64)

    # visible velocity before p and after q (over the last / next 1 s, zero if none)
    b5 = pv[np.maximum(p - 5, 0), j]
    okb = (b5 >= ctx["pstart"][p]) & (b5 >= 0) & (p - b5 >= 1) & (p - b5 <= FPS)
    vp = np.where(okb[:, None], (xp - xy[np.maximum(b5, 0), j]) / np.maximum(p - b5, 1)[:, None] * FPS, 0.0)
    f5 = nx[np.minimum(q + 5, N - 1), j]
    okf = (f5 > q) & (f5 < N) & (f5 <= pe) & (f5 - q <= FPS)
    vq = np.where(okf[:, None], (xy[np.minimum(f5, N - 1), j] - xq) / np.maximum(f5 - q, 1)[:, None] * FPS, 0.0)

    # interpolation (gap <= 10 s) and dead reckoning (gap > 10 s)
    lam = (a / (a + b))[:, None]
    LERP = xp + lam * (xq - xp)
    F = xp + vp * TAU * (1 - np.exp(-a / TAU))[:, None]
    B = xq - vq * TAU * (1 - np.exp(-b / TAU))[:, None]
    wF = (b / (a + b))[:, None]
    D = wF * F + (1 - wF) * B

    # formation template: residual to own-team centroid over the 5 min of visible frames before p (after q)
    CR, CN = ctx["CR"], ctx["CN"]
    lo_b = np.maximum(p - TMPL_WIN + 1, ps)
    nb = CN[p + 1, j] - CN[lo_b, j]
    sb = CR[p + 1, j] - CR[lo_b, j]
    hi_a = np.minimum(q + TMPL_WIN - 1, pe)
    na = CN[hi_a + 1, j] - CN[q, j]
    sa = CR[hi_a + 1, j] - CR[q, j]
    use_b = nb > 0
    cnt = np.where(use_b, nb, na)
    ssum = np.where(use_b[:, None], sb, sa)
    has = cnt > 0
    m5 = ssum / np.maximum(cnt, 1)[:, None]
    m5[~has] = np.nan
    c_own = ctx["c_own"][t, j]
    T = c_own + m5
    w = (1 - np.exp(-np.minimum(a, b) / W_TAU))[:, None]
    long_gap = (gap > SHORT_GAP)[:, None]
    blend = np.where(has[:, None], (1 - w) * D + w * T, D)
    A = np.where(long_gap, blend, LERP)

    # role proxy: mean residual over the whole period (visible frames of the player)
    cnt_p = CN[pe + 1, j] - CN[ps, j]
    rol = (CR[pe + 1, j] - CR[ps, j]) / np.maximum(cnt_p, 1)[:, None]

    # team context at t
    team_j = ctx["team"][j]
    st0, st1, sta = ctx["st"][0][t], ctx["st"][1][t], ctx["st"][2][t]
    own = np.where((team_j == 0)[:, None], st0, st1)
    opp = np.where((team_j == 0)[:, None], st1, st0)
    # column order = FEATURES
    feats = np.column_stack([
        a, b, gap, team_j.astype(np.float64),
        xp[:, 0], xp[:, 1], xq[:, 0], xq[:, 1],
        vp[:, 0], vp[:, 1], vq[:, 0], vq[:, 1],
        A[:, 0], A[:, 1], T[:, 0], T[:, 1], m5[:, 0], m5[:, 1], rol[:, 0], rol[:, 1],
        own[:, 0], own[:, 1], own[:, 2], own[:, 3], own[:, 4],
        opp[:, 0], opp[:, 1], opp[:, 2], opp[:, 3], opp[:, 4],
        sta[:, 0], sta[:, 1], sta[:, 2], sta[:, 3], sta[:, 4],
    ]).astype(np.float32)
    assert feats.shape[1] == len(FEATURES)
    return dict(A=A, LERP=LERP, D=D, hold=xp, gap=gap, elapsed=a, feats=feats, has_tmpl=has)


# ----------------------------------------------------------------------------- stages
def rows_for(gid):
    """Training rows: truth-hidden frames (seed 1000+i and 5000+i), every TRAIN_STEP-th frame."""
    i = gid_index(gid)
    truth = load_truth(gid)
    Xs, Ys, n_all = [], [], 0
    for seed in (1000 + i, 5000 + i):
        xy_d = degrade(truth, seed)
        ctx = build_context(xy_d, truth["team"], truth["period"])
        t, j = ctx["t"], ctx["j"]
        y = truth["xy_s"][t, j].astype(np.float64)
        keep = (t % TRAIN_STEP == 0) & np.isfinite(y[:, 0])
        n_all += int(keep.sum())
        q = quantities(ctx, t[keep], j[keep])
        Xs.append(q["feats"])
        Ys.append((y[keep] - q["A"]).astype(np.float32))
        del ctx, xy_d, q
        gc.collect()
    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(os.path.join(OUT, f"rows_{gid}.npz"), X=np.concatenate(Xs), dA=np.concatenate(Ys))
    log(f"{gid}: {n_all} training rows (both seeds), peak RSS {peak_rss():.0f} MB")


def rows_stage():
    for gid in GIDS:
        if not os.path.exists(os.path.join(OUT, f"rows_{gid}.npz")):
            rows_for(gid)


def fit_stage():
    os.makedirs(IMP_DIR, exist_ok=True)
    rows = {g: np.load(os.path.join(OUT, f"rows_{g}.npz")) for g in GIDS}
    for gid in GIDS:
        path = os.path.join(IMP_DIR, f"imputer_{gid}.joblib")
        if os.path.exists(path):
            continue
        others = [o for o in GIDS if o != gid]
        X = np.concatenate([rows[o]["X"] for o in others])
        Y = np.concatenate([rows[o]["dA"] for o in others])
        regs = []
        for k in (0, 1):
            regs.append(HistGradientBoostingRegressor(max_iter=200, learning_rate=0.1, random_state=k)
                        .fit(X, Y[:, k]))
        joblib.dump(dict(regs=regs, features=FEATURES, trained_on=others, n_rows=len(X)), path, compress=3)
        log(f"imputer for {gid}: {len(X)} rows from {len(others)} matches")
        del X, Y, regs
        gc.collect()


def impute_stage(method, gid):
    """Imputed degraded array (seed 1000+i) for all candidate frames, float32, NaN elsewhere unchanged."""
    assert method in ("A", "B")
    os.makedirs(IMP_DIR, exist_ok=True)
    i = gid_index(gid)
    truth = load_truth(gid)
    xy_d = degrade(truth, 1000 + i)
    ctx = build_context(xy_d, truth["team"], truth["period"])
    t, j = ctx["t"], ctx["j"]
    q = quantities(ctx, t, j)
    pred = q["A"]
    if method == "B":
        imp = joblib.load(os.path.join(IMP_DIR, f"imputer_{gid}.joblib"))
        assert imp["features"] == FEATURES
        X = q["feats"]
        dA = np.column_stack([r.predict(X) for r in imp["regs"]])
        pred = q["A"] + dA
    out = xy_d.copy()
    out[t, j] = pred.astype(np.float32)
    np.save(os.path.join(IMP_DIR, f"{method}_{gid}.npy"), out)
    truth_fin = np.isfinite(truth["xy_s"][t, j, 0])
    in_play = np.isin(truth["period"], (1, 2))
    hidden_truth = np.isfinite(truth["xy_s"][..., 0]) & (~ctx["seen"]) & in_play[:, None]
    summary = dict(gid=gid, method=method, candidates=int(len(t)), candidates_truth_on=int(truth_fin.sum()),
                   hidden_truth_frames=int(hidden_truth.sum()),
                   hidden_truth_in_span=int(hidden_truth[t, j].sum()))
    with open(os.path.join(IMP_DIR, f"summary_{method}_{gid}.json"), "w") as fh:
        json.dump(summary, fh)
    log(f"{method} {gid}: {summary}")


def poserr_stage():
    """Position error (m) on the truth-hidden players (seed 1000+i), cross-fitted B, and hold-last baseline."""
    rows = []
    pool = {}
    for gid in GIDS:
        i = gid_index(gid)
        truth = load_truth(gid)
        xy_d = degrade(truth, 1000 + i)
        ctx = build_context(xy_d, truth["team"], truth["period"])
        t, j = ctx["t"], ctx["j"]
        y = truth["xy_s"][t, j].astype(np.float64)
        ok = np.isfinite(y[:, 0])
        q = quantities(ctx, t[ok], j[ok])
        imp = joblib.load(os.path.join(IMP_DIR, f"imputer_{gid}.joblib"))
        dA = np.column_stack([r.predict(q["feats"]) for r in imp["regs"]])
        preds = {"A": q["A"], "B": q["A"] + dA, "hold": q["hold"]}
        dur = q["elapsed"]  # time since the last visible frame of the player, s (run length is always > 10 s here)
        runs_le10 = int(np.sum(q["gap"] <= 10.0))
        hidden_truth = np.isfinite(truth["xy_s"][..., 0]) & (~ctx["seen"]) & np.isin(truth["period"], (1, 2))[:, None]
        n_hidden = int(hidden_truth.sum())
        n_out = int(hidden_truth.sum() - ok.sum())
        pool.setdefault("hidden_truth", 0)
        pool["hidden_truth"] += n_hidden
        pool["outside_span"] = pool.get("outside_span", 0) + n_out
        bins = {"lt2": dur < 2, "2to10": (dur >= 2) & (dur <= 10), "gt10": dur > 10, "all": np.ones(len(dur), bool)}
        for name, p in preds.items():
            err = np.hypot(*(p - y[ok]).T)
            for bn, sel in bins.items():
                e = err[sel]
                rows.append(dict(gid=gid, method=name, bin=bn, n=int(sel.sum()),
                                 median=float(np.median(e)) if e.size else np.nan,
                                 p90=float(np.percentile(e, 90)) if e.size else np.nan))
        log(f"{gid}: hidden on-pitch frames {n_hidden}, inside span {int(ok.sum())}, outside {n_out}, "
            f"hidden runs <= 10 s among evaluated frames: {runs_le10}")
        del truth, xy_d, ctx, q
        gc.collect()
    df = pd.DataFrame(rows)
    os.makedirs(OUT, exist_ok=True)
    df.to_csv(os.path.join(OUT, "poserr.csv"), index=False)
    pivot = df[df["gid"].isin(GIDS)].groupby(["method", "bin"]).agg(
        n=("n", "sum"), median=("median", "median"), p90=("p90", "median")).round(3)
    print("\nposition error (m) by time since last visible frame (bins), medians over the 7 matches' per-match values:")
    print(pivot.to_string())
    print(f"\ntruth-hidden on-pitch frames (seed 1000+i, 7 matches): {pool['hidden_truth']}; "
          f"outside the observed span (not imputable): {pool['outside_span']} "
          f"({pool['outside_span'] / pool['hidden_truth']:.1%})")
    print(f"peak RSS {peak_rss():.0f} MB, wall {time.time() - T0:.0f}s")


def main(argv):
    if not argv:
        raise SystemExit(__doc__)
    cmd = argv[0]
    if cmd == "rows":
        rows_stage()
    elif cmd == "fit":
        fit_stage()
    elif cmd == "impute":
        impute_stage(argv[1], argv[2])
    elif cmd == "poserr":
        poserr_stage()
    else:
        raise SystemExit(f"unknown stage {cmd}")


if __name__ == "__main__":
    main(sys.argv[1:])
