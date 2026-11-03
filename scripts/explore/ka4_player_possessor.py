"""KA4 (Suite K): per-player "is he the ball holder?" GBM without the ball + player-level HMM, fused as a
team emission next to P_free (PathCRF-lite, CPU only).

Stages (one match per process, run in this order; everything is cached in out/explore/ka4/):
    python scripts/explore/ka4_player_possessor.py feat GID    5 Hz per-player features on exp-068 degraded players
    python scripts/explore/ka4_player_possessor.py lomo GID    LOMO GBM -> scores -> player-level forward-backward
    python scripts/explore/ka4_player_possessor.py judge       diagnostics + fusion w-sweep with the exp-068 judge
    python scripts/explore/ka4_player_possessor.py all         everything, resumable

Target: the holder = possessor in `control` frames, flight sender in `flight` frames (exp-071 labels), only
where the fine controller team agrees with the provider H/A label. Only aggregates are printed.
"""
import gc
import os
import resource
import sys
import time
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import dfl_lib  # noqa: E402

FPS = 25
SUB = 5                      # 25 Hz -> 5 Hz
DT = SUB / FPS               # 0.2 s
GIDS = dfl_lib.MATCHES
TUNE = ("J03WOH", "J03WOY", "J03WPY", "J03WQQ", "J03WR9")
TEST = ("J03WMX", "J03WN1")
OUT = os.path.join(ROOT, "out", "explore", "ka4")
KL1 = os.path.join(ROOT, "out", "explore", "kl1")
DEG = os.path.join(ROOT, "out", "explore", "exp068", "dfl")
SHIFTS = (-5, -2, 2, 5)      # +-1.0 s and +-0.4 s at 5 Hz
NEG_RATE = 0.2               # negatives kept 1:5 relative to positives (approximately)
STAY = 0.85                  # player-level HMM self-transition per 0.2 s step
T0 = time.time()

BASE = ["d_opp1", "d_opp2", "n_opp5", "n_opp10", "n_press", "close_sum", "close_max", "speed", "accel",
        "cod04", "cod10", "support_rad", "n_team15", "dgoal_own", "dgoal_opp", "dx_team", "dy_team",
        "dx_play", "dy_play", "dcent_play", "speed_rank",
        "spread_x", "spread_y", "nvis_team", "nvis_opp"]
N_PLAYER_LEVEL = 21          # the first 21 are shifted for context; the last 4 are team level
NAMES = BASE + [f"{b}@{s:+d}" for s in SHIFTS for b in BASE[:N_PLAYER_LEVEL]]


def log(msg):
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def peak_rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def path(prefix, gid, ext="npz"):
    return os.path.join(OUT, f"{prefix}_{gid}.{ext}")


# ----------------------------------------------------------------------------- features
def angle_between(a, b):
    """Angle in degrees between vectors a, b (..., 2); NaN if either is ~0 or missing."""
    na, nb = np.linalg.norm(a, axis=-1), np.linalg.norm(b, axis=-1)
    cos = (a * b).sum(-1) / np.maximum(na * nb, 1e-6)
    ang = np.degrees(np.arccos(np.clip(cos, -1, 1)))
    return np.where((na > 0.5) & (nb > 0.5), ang, np.nan)


def shift_arr(a, k):
    """out[t] = a[t + k], NaN padded."""
    out = np.full_like(a, np.nan)
    if k > 0:
        out[:-k] = a[k:]
    else:
        out[-k:] = a[:k]
    return out


def base_features(P, team, L, W, sign_team):
    """P: (T, S, 2) float32 positions at 5 Hz (NaN hidden); team (S,) 0/1; sign_team: (T, 2) attack direction
    (+1 / -1) of team 0 / 1 per frame. Returns (T, S, len(BASE)) float32 (NaN for hidden players)."""
    T, S, _ = P.shape
    vis = np.isfinite(P[..., 0])
    V = np.full_like(P, np.nan)
    V[1:-1] = (P[2:] - P[:-2]) / (2 * DT)
    speed = np.linalg.norm(V, axis=-1)
    accel = np.full((T, S), np.nan, np.float32)
    accel[1:-1] = (speed[2:] - speed[:-2]) / (2 * DT)
    cod04 = angle_between(shift_arr(V, -1), shift_arr(V, 1))
    cod10 = angle_between(shift_arr(V, -2), shift_arr(V, 3))
    opp = team[:, None] != team[None, :]
    same = (team[:, None] == team[None, :]) & ~np.eye(S, dtype=bool)
    F = np.full((T, S, len(BASE)), np.nan, np.float32)
    ix = {n: i for i, n in enumerate(BASE)}
    step = 2000
    for a in range(0, T, step):
        b = min(T, a + step)
        p, v = P[a:b], V[a:b]
        diff = p[:, :, None, :] - p[:, None, :, :]            # (t, i, j, 2) = p_i - p_j
        D = np.linalg.norm(diff, axis=-1)
        D = np.where(np.isfinite(D), D, np.inf)
        Do = np.where(opp[None], D, np.inf)
        part = np.partition(Do, 1, axis=2)[:, :, :2]
        part.sort(axis=2)
        F[a:b, :, ix["d_opp1"]] = np.where(np.isfinite(part[..., 0]), part[..., 0], np.nan)
        F[a:b, :, ix["d_opp2"]] = np.where(np.isfinite(part[..., 1]), part[..., 1], np.nan)
        F[a:b, :, ix["n_opp5"]] = (Do < 5).sum(2)
        F[a:b, :, ix["n_opp10"]] = (Do < 10).sum(2)
        # opponents j approaching i: unit vector j -> i is diff / D; vj . u
        u = diff / np.maximum(D, 1e-3)[..., None]
        vj = v[:, None, :, :]                                   # velocity of j, broadcast over i
        vi = v[:, :, None, :]
        vj0 = np.nan_to_num(vj)
        sp_j = np.linalg.norm(vj0, axis=-1)
        proj = (vj0 * u).sum(-1)                                # speed of j towards i
        cosang = proj / np.maximum(sp_j, 1e-3)
        press = opp[None] & (D < 20) & (sp_j > 1.0) & (cosang > np.cos(np.radians(30)))
        F[a:b, :, ix["n_press"]] = press.sum(2)
        rel = ((vj0 - np.nan_to_num(vi)) * u).sum(-1)           # closing speed j -> i (relative)
        near = opp[None] & (D < 15)
        relp = np.where(near, np.maximum(rel, 0), 0)
        F[a:b, :, ix["close_sum"]] = relp.sum(2)
        F[a:b, :, ix["close_max"]] = relp.max(2)
        # teammates moving away from i (support runs): vj . unit(i -> j) = -(vj . u)
        tm = same[None] & (D < 30)
        away = np.where(tm, -proj, np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            F[a:b, :, ix["support_rad"]] = np.nanmean(away, axis=2)
        F[a:b, :, ix["n_team15"]] = (same[None] & (D < 15)).sum(2)
        del diff, D, Do, u, vj0, sp_j, proj, cosang, press, rel, near, relp, tm, away
    F[..., ix["speed"]] = speed
    F[..., ix["accel"]] = accel
    F[..., ix["cod04"]] = cod04
    F[..., ix["cod10"]] = cod10
    # orientation, goals, centroids
    s_i = sign_team[:, team]                                    # (T, S) +1 if the player's team attacks +x
    x, y = P[..., 0], P[..., 1]
    own_x = np.where(s_i > 0, 0.0, L)
    opp_x = np.where(s_i > 0, L, 0.0)
    F[..., ix["dgoal_own"]] = np.hypot(x - own_x, y - W / 2)
    F[..., ix["dgoal_opp"]] = np.hypot(x - opp_x, y - W / 2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        cen = np.stack([np.nanmean(np.where(team[None] == t, P[..., 0], np.nan), 1) for t in (0, 1)], 1)
        ceny = np.stack([np.nanmean(np.where(team[None] == t, P[..., 1], np.nan), 1) for t in (0, 1)], 1)
        cx_t, cy_t = cen[:, team], ceny[:, team]
        F[..., ix["dx_team"]] = (x - cx_t) * s_i
        F[..., ix["dy_team"]] = y - cy_t
        px, py = np.nanmean(P[..., 0], 1)[:, None], np.nanmean(P[..., 1], 1)[:, None]
        F[..., ix["dx_play"]] = (x - px) * s_i
        F[..., ix["dy_play"]] = y - py
        F[..., ix["dcent_play"]] = np.hypot(x - px, y - py)
        # speed rank among visible players (0..1)
        r = np.argsort(np.argsort(np.where(vis, speed, -1), axis=1), axis=1).astype(np.float32)
        nv = vis.sum(1, keepdims=True)
        F[..., ix["speed_rank"]] = (r - (P.shape[1] - nv)) / np.maximum(nv - 1, 1)
        for t in (0, 1):
            m = team[None] == t
            sx = np.nanstd(np.where(m, P[..., 0], np.nan), 1)
            sy = np.nanstd(np.where(m, P[..., 1], np.nan), 1)
            nvt = (vis & m).sum(1)
            sel = m & np.ones((T, 1), bool)
            F[..., ix["spread_x"]] = np.where(sel, sx[:, None], F[..., ix["spread_x"]])
            F[..., ix["spread_y"]] = np.where(sel, sy[:, None], F[..., ix["spread_y"]])
            F[..., ix["nvis_team"]] = np.where(sel, nvt[:, None], F[..., ix["nvis_team"]])
            F[..., ix["nvis_opp"]] = np.where(sel, (vis & ~m).sum(1)[:, None], F[..., ix["nvis_opp"]])
    F[~vis] = np.nan
    return F


def attack_sign_per_period(xy_d, team, period, L):
    """(N, 2) attack direction of team 0 / 1 per frame: a team attacks +x when its visible mean x < L/2."""
    out = np.ones((len(period), 2), np.int8)
    for p in (1, 2):
        m = period == p
        if not m.any():
            continue
        for t in (0, 1):
            mx = np.nanmean(xy_d[m][:, team == t, 0])
            out[m, t] = 1 if mx < L / 2 else -1
    return out


def holder_labels(g, gid):
    """Per 25 Hz frame: holder slot (-1 none), label-valid flag (control/flight and fine team == provider)."""
    lab = pd.read_csv(os.path.join(KL1, f"labels_{gid}.csv.gz"))
    n = len(g.period)
    slot_name = np.array([f"{'home' if t == 0 else 'away'}_{s}" for t, s in zip(g.team, g.players["shirt"])],
                         dtype=object)
    name2slot = {nm: i for i, nm in enumerate(slot_name)}
    fi = lab["frame_idx"].values
    kind = np.full(n, "none", dtype=object)
    kind[fi] = lab["kind"].values
    holder = np.full(n, -1, np.int16)
    src = np.where(lab["kind"].values == "control", lab["possessor"].values, lab["flight_from"].values)
    h = np.array([name2slot.get(s, -1) if isinstance(s, str) else -1 for s in src], np.int16)
    holder[fi] = h
    ctrl_team = np.full(n, -1, np.int8)
    ctrl_team[fi] = lab["controller_team"].values
    codes = np.full(n, 3, np.int8)
    codes[(g.status == 1) & (g.poss == 1)] = 0
    codes[(g.status == 1) & (g.poss == 2)] = 1
    codes[g.status != 1] = 2
    live_kind = np.isin(kind, ("control", "flight"))
    agree = live_kind & (ctrl_team == codes) & (codes < 2)
    stats = dict(n_live_kind=int(live_kind.sum()), n_agree=int(agree.sum()),
                 n_provider_live=int(np.sum(codes < 2)),
                 n_holder_unmapped=int(np.sum(agree & (holder < 0))))
    ok = agree & (holder >= 0)
    return holder, ok, kind, codes, stats


def stage_feat(gid):
    if os.path.exists(path("feat", gid)):
        log(f"{gid}: feat cached")
        return
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    import exp057_dfl_inputs as e57
    from deadlib import truncate_like
    from exp026_v5 import barath_inputs
    t0 = time.time()
    i = GIDS.index(gid)
    rng = np.random.default_rng(1000 + i)
    g = dfl_lib.load_game(gid)
    L, W = (float(v) for v in g.info["pitch"])
    xy_s = e57.smooth_players(g.xy)
    counts = np.asarray(barath_inputs()[1])
    xy_d = truncate_like(xy_s, counts, block=250, rng=rng)
    del xy_s
    play = np.isin(g.period, (1, 2))
    # pairing check against exp-068 (visible counts per play frame)
    vis_after = np.isfinite(xy_d[..., 0]).sum(1)
    st = np.load(os.path.join(DEG, f"stats_{gid}.npz"))
    if not np.array_equal(vis_after[play].astype(np.int16), st["vis_after"]):
        raise ValueError("degradation differs from exp-068")
    team = np.asarray(g.team, np.int8)
    sign25 = attack_sign_per_period(xy_d, team, g.period, L)
    holder, ok, kind, codes, lstats = holder_labels(g, gid)
    idx5 = np.arange(0, len(g.period), SUB)
    P = xy_d[idx5].astype(np.float32)
    del xy_d
    F = base_features(P, team, L, W, sign25[idx5])
    vis = np.isfinite(P[..., 0])
    Fs = [F] + [shift_arr(F[..., :N_PLAYER_LEVEL], k) for k in SHIFTS]
    X = np.concatenate(Fs, axis=2)                              # (T5, S, n_feat)
    del Fs, F
    T5, S, nf = X.shape
    assert nf == len(NAMES)
    rows_t, rows_s = np.nonzero(vis)
    Xr = X[rows_t, rows_s]
    del X
    h5 = holder[idx5]
    ok5 = ok[idx5]
    y = np.where(ok5[rows_t], (h5[rows_t] == rows_s).astype(np.int8), -1).astype(np.int8)
    holder_vis = ok5 & vis[np.arange(T5), np.clip(h5, 0, None)]
    stats = dict(lstats, n5_labeled=int(ok5.sum()), n5_holder_visible=int(holder_vis.sum()),
                 n_rows=len(rows_t), n_pos=int((y == 1).sum()))
    np.savez(path("feat", gid), X=Xr, rows_t=rows_t.astype(np.int32), rows_s=rows_s.astype(np.int8), y=y,
             vis=vis, team=team, holder5=h5, ok5=ok5, codes5=codes[idx5], period5=g.period[idx5],
             n25=np.int64(len(g.period)), stats=np.array(list(stats.items()), dtype=object))
    log(f"{gid}: feat {Xr.shape} rows, {time.time() - t0:.0f}s, peak {peak_rss():.0f} MB; "
        + ", ".join(f"{k}={v}" for k, v in stats.items()))


# ----------------------------------------------------------------------------- model + decoder
def load_feat(gid, mmap=False):
    return np.load(path("feat", gid), allow_pickle=True)


def train_block(gid, rng):
    z = load_feat(gid)
    y, X = z["y"], z["X"]
    keep = (y == 1) | ((y == 0) & (rng.random(len(y)) < NEG_RATE))
    return X[keep], y[keep]


def correct(p, r=NEG_RATE):
    p = p.astype(np.float64)
    return (p * r / (1 - p + p * r)).astype(np.float32)


def forward_backward(e, team, period5):
    """e: (T, S) emission of every slot (0 for hidden), loose emission per team added as 2 states.
    Returns marginal of home (team 0) per frame. Dense transition: stay STAY; a player leaves to any other
    player of the pitch or to loose of his own team; loose leaves to any player."""
    T, S = e.shape
    K = S + 2
    cls_team = np.r_[team, 0, 1]
    A = np.zeros((K, K))
    for s in range(K):
        if s < S:
            tgt = [j for j in range(K) if j != s and (j < S or j == S + team[s])]
        else:
            tgt = list(range(S))
        A[s, s] = STAY
        A[s, tgt] = (1 - STAY) / len(tgt)
    out = np.full(T, 0.5, np.float32)
    for p in (1, 2):
        idx = np.flatnonzero(period5 == p)
        if idx.size == 0:
            continue
        E = e[idx].astype(np.float64)
        ssum = E.sum(1)
        loose = np.clip(1 - ssum, 0.05, 1.0)
        EE = np.concatenate([E, loose[:, None] / 2, loose[:, None] / 2], 1)
        EE = EE / EE.sum(1, keepdims=True)
        n = len(idx)
        al = np.zeros((n, K))
        a = np.full(K, 1.0 / K) * EE[0]
        al[0] = a / a.sum()
        for t in range(1, n):
            a = (al[t - 1] @ A) * EE[t]
            al[t] = a / max(a.sum(), 1e-300)
        be = np.ones((n, K))
        for t in range(n - 2, -1, -1):
            b = A @ (EE[t + 1] * be[t + 1])
            be[t] = b / max(b.sum(), 1e-300)
        post = al * be
        post /= post.sum(1, keepdims=True)
        out[idx] = post[:, cls_team == 0].sum(1)
    return out


def stage_lomo(gid):
    from sklearn.ensemble import HistGradientBoostingClassifier
    if os.path.exists(path("ppath", gid)):
        log(f"{gid}: ppath cached")
        return
    t0 = time.time()
    rng = np.random.default_rng(7)
    Xs, ys = [], []
    for o in GIDS:
        if o == gid:
            continue
        X, y = train_block(o, rng)
        Xs.append(X)
        ys.append(y)
    X, y = np.concatenate(Xs), np.concatenate(ys)
    del Xs, ys
    log(f"{gid}: train {X.shape}, positives {int(y.sum())} ({y.mean():.3f}), peak {peak_rss():.0f} MB")
    clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, max_leaf_nodes=31,
                                         random_state=0).fit(X, y)
    del X, y
    gc.collect()
    z = load_feat(gid)
    p = correct(clf.predict_proba(z["X"])[:, 1])
    T5, S = z["vis"].shape
    sc = np.zeros((T5, S), np.float32)
    sc[z["rows_t"], z["rows_s"]] = p
    ppath5 = forward_backward(sc, z["team"], z["period5"])
    n25 = int(z["n25"])
    idx5 = np.arange(0, n25, SUB)
    ppath25 = np.interp(np.arange(n25), idx5, ppath5).astype(np.float32)
    np.savez_compressed(path("ppath", gid), p_path_home25=ppath25, p_path_home5=ppath5, scores5=sc)
    log(f"{gid}: ppath done, {time.time() - t0:.0f}s, peak {peak_rss():.0f} MB")


# ----------------------------------------------------------------------------- judge
def diag(gid, d, z_lomo, masks):
    """Frame-level team accuracy of argmax P_path vs provider H/A on live frames, and player top-1."""
    from exp026_v5 import logit
    pz = np.load(path("ppath", gid))
    pp = pz["p_path_home25"]
    codes = d["codes"]
    live = d["play"] & np.isin(codes, (0, 1))
    pfree_away = z_lomo["p_free_v7deg"]
    res = {}
    acc_path = ((pp < 0.5) == (codes == 1))     # P_path is P(home); away if < 0.5
    acc_free = ((pfree_away > 0.5) == (codes == 1))
    for name, m in (("all", np.ones(len(live), bool)),) + tuple(masks.items()):
        sel = live & m
        res[f"path_{name}"] = float(acc_path[sel].mean())
        res[f"free_{name}"] = float(acc_free[sel].mean())
        sel = live & ~m
        if name != "all":
            res[f"path_not_{name}"] = float(acc_path[sel].mean())
            res[f"free_not_{name}"] = float(acc_free[sel].mean())
    # player top-1 on labeled 5 Hz frames with holder visible
    f = load_feat(gid)
    sc, ok5, h5, vis = pz["scores5"], f["ok5"], f["holder5"], f["vis"]
    hv = ok5 & vis[np.arange(len(h5)), np.clip(h5, 0, None)]
    top = np.argmax(np.where(vis, sc, -1), 1)
    res["top1_holder_visible"] = float(np.mean(top[hv] == h5[hv]))
    res["top1_all_labeled"] = float(np.mean(top[ok5] == h5[ok5]))
    tt = f["team"][top]
    codes5 = f["codes5"]
    res["top1_team_acc"] = float(np.mean(tt[ok5] == codes5[ok5]))
    res["holder_visible_share"] = float(hv.sum() / max(ok5.sum(), 1))
    return res


def fuse(d, z, pp_home, w):
    from exp026_v5 import logit, sig
    lb = np.clip(pp_home, 0.02, 0.98)
    pf0 = np.clip(z["p_free_v7deg"].astype(np.float64), 1e-4, 1 - 1e-4)
    pf = sig(logit(pf0) - w * logit(lb)).astype(np.float32)   # P_free is P(away): + w * logit(P_path(away))
    prior = float(z["prior_train"])
    pb = z["p_ball_v7deg"]
    pv = sig(logit(pb) + logit(pf) - logit(prior))
    return pv, pf, prior


def stage_judge(ws=(0.0, 0.25, 0.5, 1.0)):
    from exp026_v5 import barath_inputs
    from exp057_dfl_judge import decode, donor_masks, score
    from exp068_dfl_judge import degraded_match
    bv = np.asarray(barath_inputs()[0], bool)
    csv = os.path.join(OUT, "judge_rows.csv")
    rows, drows = [], []
    for gid in GIDS:
        d, z = degraded_match(gid)
        masks = donor_masks(d["play"], bv)
        pp = np.load(path("ppath", gid))["p_path_home25"]
        drows.append(dict(gid=gid, **diag(gid, d, z, {"donor0k": masks["donor0k"], "native": d["native"]})))
        for w in ws:
            pv, pf, prior = fuse(d, z, pp, w)
            dd = dict(d, prior=prior)
            for mname, vis in masks.items():
                pt = np.where(vis & d["native"], pv, pf)
                pred = decode(pt, d["pdead"]["w8"], dd, vis, d["ball_out"])
                rows.append(dict(gid=gid, w=w, mask=mname, **score(d, pred, vis)))
        log(f"{gid} judged, peak {peak_rss():.0f} MB")
        pd.DataFrame(rows).to_csv(csv, index=False)
    df = pd.DataFrame(rows)
    pd.DataFrame(drows).to_csv(os.path.join(OUT, "diag.csv"), index=False)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    print("\n--- diagnostics per match ---")
    print(pd.DataFrame(drows).set_index("gid").round(3).T.to_string())
    cols = [c for c in df.columns if c not in ("gid", "w", "mask")]
    dm = df.groupby(["gid", "w"], as_index=False)[cols].mean()
    dm.to_csv(os.path.join(OUT, "judge.csv"), index=False)
    wide = dm.pivot(index="gid", columns="w", values="sf1")
    print("\n--- spellF1 per match and w (w=0 is v7deg) ---")
    print(wide.round(4).to_string())
    base = wide[0.0]
    tune = list(TUNE)
    tune_gain = {w: float((wide.loc[tune, w] - base[tune]).mean()) for w in ws}
    print("tune gain by w:", {k: round(v, 4) for k, v in tune_gain.items()})
    wbest = max(ws, key=lambda w: tune_gain[w])
    print(f"chosen w (DFL-tune): {wbest}")
    dl = wide[wbest] - base
    tab = pd.DataFrame({"v7deg": base, "KA4": wide[wbest], "delta": dl,
                        "W/L": np.where(dl > 1e-9, "W", np.where(dl < -1e-9, "L", "="))})
    tab["set"] = ["tune" if g in TUNE else "TEST" for g in tab.index]
    print(tab.round(4).to_string())
    t = dl[list(TEST)]
    print(f"TEST mean delta {t.mean():+.4f} (per match {t.round(4).to_dict()}); all-7 mean {dl.mean():+.4f} "
          f"W/L {int((dl > 1e-9).sum())}/{int((dl < -1e-9).sum())} (in-sample for tune)")
    for w in (0.0, wbest):
        sub = dm[dm["w"] == w]
        print(f"w={w}: ", sub[["sf1", "poss_pm", "rec_lt2", "rec_2to5", "rec_ge5"]].mean().round(4).to_dict())
    ok = (t.mean() > 0.01) and (t > 0).all() and (dl.mean() > 0.01) and (int((dl > 0).sum()) >= 6)
    print("candidate by preregistered rule:", bool(ok))


def main(argv):
    os.makedirs(OUT, exist_ok=True)
    cmd = argv[0] if argv else "all"
    if cmd == "feat":
        stage_feat(argv[1])
    elif cmd == "lomo":
        stage_lomo(argv[1])
    elif cmd == "judge":
        stage_judge()
    elif cmd == "all":
        for gid in GIDS:
            stage_feat(gid)
            gc.collect()
        for gid in GIDS:
            stage_lomo(gid)
            gc.collect()
        stage_judge()
    else:
        raise SystemExit(__doc__)
    log(f"peak RSS {peak_rss():.0f} MB")


if __name__ == "__main__":
    main(sys.argv[1:])
