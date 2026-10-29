"""exp-054: Goalkeeper team-swap / ghost-slot anatomy and cleaning in BAR-ATH.

Diagnostic and experiment for the user observation:
"Sometimes the tracker detects the goalkeeper as the opposite team."

Finds that slots 23 (H GK) and 45 (A GK) never enter the middle third (x in [35,70]m = 0%),
but the provider's tracker places slot 45 at H's goal (x < 35 m) for 13,458 play frames (8.63%)
and slot 23 at A's goal (x > L-35 m) for 1,566 play frames (1.00%). In 100% of the frames where
the wrong-team GK slot has an active velocity detection, the home GK slot has velocity=NaN
(an interpolated ghost). Furthermore, fb_ball.py defines each team's GK per frame via argmin/argmax(x),
so a wrong-end GK slot is treated as an outfield striker standing inside the opponent's goal box.

Tests cleaning this in memory (without overwriting cached feature files) on:
  1) pseudo-labels (featlib.labels),
  2) the 5 ball feature families (ball_pressure, ball_structure, ball_space, ball_graph, ball_motion),
  3) P_ball, P_both, P_vis, P_dead, and the joint H/A/D decoder (v4).

Run from repo root:
    OMP_NUM_THREADS=4 uv run python scripts/explore/exp054_goalkeeper_swap.py
"""
import copy
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "scripts", "explore"))
sys.path.insert(0, os.path.join(ROOT, "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.spatial import ConvexHull, Delaunay, QhullError  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

import featlib  # noqa: E402
import rvlib  # noqa: E402
import make_submission as ms  # noqa: E402
from common import LO, HI, pm  # noqa: E402
from mtah_2027 import atd  # noqa: E402

T0 = time.time()
L_PITCH, W_PITCH = float(atd.CAMPO[0]), float(atd.CAMPO[1])
H, A = 0, 1
FPS = 25

# Constants matching fb_ball.py
VMAX_PLAYER, VMAX_BALL = 12.0, 40.0
T_REACT, VMAX_ICPT, BALL_DECEL = 0.7, 7.0, 2.0
T_GRID = np.arange(0, 6.0 + 1e-6, 0.1, dtype=np.float32)
PC_VMAX, PC_REACT, PC_SIGMA, PC_LAMBDA = 5.0, 0.7, 0.45, 4.3
PC_DT, PC_TMAX = 0.04, 10.0
LANE_CLEAR = 2.0
LL_WIN, LL_LAGS = 4 * FPS, list(range(-FPS, FPS + 1, 5))


def log(msg):
    print(f"[{time.time() - T0:6.1f}s] {msg}", flush=True)


def find_gk_slots(tr, xy_oriented, periods):
    """Per half and team, the slot most frequently deepest towards its own goal."""
    gk_slots = {}
    for h_idx, (a, b) in enumerate(periods):
        gk_slots[h_idx] = {}
        for t in (H, A):
            sl = np.flatnonzero(tr.equipo == t)
            x = xy_oriented[a:b, sl, 0]
            own = x if t == H else L_PITCH - x
            own = np.where(np.isfinite(own), own, np.inf)
            ok = np.isfinite(own.min(1))
            deep = np.argmin(own[ok], 1)
            gk_slots[h_idx][t] = int(sl[np.argmax(np.bincount(deep, minlength=len(sl)))])
    return gk_slots


def clean_goalkeepers(tr, periods):
    """Return a cleaned copy of Tracking where wrong-end GK slots and cross-team GK duplicates are fixed."""
    tr_c = copy.copy(tr)
    tr_c.xy = tr.xy.copy()
    tr_c.velocidad = tr.velocidad.copy()

    sign = featlib.attack_sign(tr)
    xy_or = featlib.oriented(tr_c.metros(tr_c.xy), sign)
    gk_slots = find_gk_slots(tr_c, xy_or, periods)

    changed_frames = np.zeros(tr.n_frames, bool)
    stats = dict(s_a_at_h=0, s_a_copied_to_h=0, s_h_at_a=0, s_h_copied_to_a=0, out_dup_h=0, out_dup_a=0)

    for h_idx, (a, b) in enumerate(periods):
        gk_h = gk_slots[h_idx][H]
        gk_a = gk_slots[h_idx][A]

        # 1) Dedicated GK slots at the wrong end of the pitch (oriented x < 35m is H end, x > L-35m is A end)
        x_or = xy_or[a:b, :, 0]
        vel = tr_c.velocidad[a:b]

        a_at_h = np.isfinite(x_or[:, gk_a]) & (x_or[:, gk_a] < 35.0)
        copy_a2h = a_at_h & np.isfinite(vel[:, gk_a]) & ~np.isfinite(vel[:, gk_h])
        stats["s_a_at_h"] += int(a_at_h.sum())
        stats["s_a_copied_to_h"] += int(copy_a2h.sum())

        h_at_a = np.isfinite(x_or[:, gk_h]) & (x_or[:, gk_h] > L_PITCH - 35.0)
        copy_h2a = h_at_a & np.isfinite(vel[:, gk_h]) & ~np.isfinite(vel[:, gk_a])
        stats["s_h_at_a"] += int(h_at_a.sum())
        stats["s_h_copied_to_a"] += int(copy_h2a.sum())

        f_copy_a2h = np.flatnonzero(copy_a2h) + a
        f_a_at_h = np.flatnonzero(a_at_h) + a
        tr_c.xy[f_copy_a2h, gk_h] = tr_c.xy[f_copy_a2h, gk_a]
        tr_c.velocidad[f_copy_a2h, gk_h] = tr_c.velocidad[f_copy_a2h, gk_a]
        tr_c.xy[f_a_at_h, gk_a] = np.nan
        tr_c.velocidad[f_a_at_h, gk_a] = np.nan

        f_copy_h2a = np.flatnonzero(copy_h2a) + a
        f_h_at_a = np.flatnonzero(h_at_a) + a
        tr_c.xy[f_copy_h2a, gk_a] = tr_c.xy[f_copy_h2a, gk_h]
        tr_c.velocidad[f_copy_h2a, gk_a] = tr_c.velocidad[f_copy_h2a, gk_h]
        tr_c.xy[f_h_at_a, gk_h] = np.nan
        tr_c.velocidad[f_h_at_a, gk_h] = np.nan

        changed_frames[f_a_at_h] = True
        changed_frames[f_h_at_a] = True

        # Refresh oriented xy after fixing dedicated GK slots
        xy_or[a:b] = featlib.oriented(tr_c.metros(tr_c.xy[a:b]), sign[a:b])

        # 2) Outfield cross-team duplicate right on top of the defending GK (< 2.0m) while isolated (> 10m from 2nd attacker)
        for own_x, opp_team, gk_def, key in [
            (xy_or[a:b, :, 0], A, gk_h, "out_dup_h"),
            (L_PITCH - xy_or[a:b, :, 0], H, gk_a, "out_dup_a"),
        ]:
            opp_slots = np.array([s for s in np.flatnonzero(tr.equipo == opp_team) if s not in (gk_h, gk_a)])
            x_opp = np.where(np.isfinite(own_x[:, opp_slots]), own_x[:, opp_slots], np.inf)
            idx_s = np.argsort(x_opp, 1)
            s1 = opp_slots[idx_s[:, 0]]
            x1 = np.take_along_axis(x_opp, idx_s[:, 0:1], 1)[:, 0]
            x2 = np.take_along_axis(x_opp, idx_s[:, 1:2], 1)[:, 0]
            y1 = xy_or[np.arange(a, b), s1, 1]
            d_gk = np.hypot(own_x[:, gk_def] - x1, xy_or[a:b, gk_def, 1] - y1)
            dup = (x1 < 12.0) & ((x2 - x1) > 10.0) & (d_gk < 2.0)
            f_dup = np.flatnonzero(dup) + a
            s_dup = s1[dup]
            tr_c.xy[f_dup, s_dup] = np.nan
            tr_c.velocidad[f_dup, s_dup] = np.nan
            changed_frames[f_dup] = True
            stats[key] += int(dup.sum())

    return tr_c, changed_frames, stats


def _shift(x, L):
    y = np.full_like(x, np.nan)
    if L > 0:
        y[L:] = x[:-L]
    elif L < 0:
        y[:L] = x[-L:]
    else:
        y[:] = x
    return y


def _wcorr(x, y, win, min_n=None):
    min_n = min_n or win // 2
    ok = np.isfinite(x) & np.isfinite(y)
    xv = np.where(ok, x, 0.0)
    yv = np.where(ok, y, 0.0)
    s = lambda a: pd.Series(a).rolling(win, center=True, min_periods=1).sum().values  # noqa: E731
    n = s(ok.astype(np.float64))
    sx, sy = s(xv), s(yv)
    sxx, syy, sxy = s(xv * xv), s(yv * yv), s(xv * yv)
    cov = sxy - sx * sy / np.maximum(n, 1)
    vx = sxx - sx * sx / np.maximum(n, 1)
    vy = syy - sy * sy / np.maximum(n, 1)
    denom = np.sqrt(np.maximum(vx * vy, 0.0))
    c = np.where((n >= min_n) & (denom > 1e-9), cov / np.maximum(denom, 1e-9), np.nan)
    return np.clip(c, -1.0, 1.0).astype(np.float32)


def patch_ball_features(tr_c, X_ball_orig, changed_frames):
    """Recompute the 5 BALL families only on the ball-visible frames affected by clean_goalkeepers."""
    N, S = tr_c.n_frames, tr_c.n_slots
    team_slot = tr_c.equipo.astype(np.int8)
    P = featlib.oriented_xy(tr_c)
    B = featlib.oriented_ball(tr_c)
    vis_p = np.isfinite(P[..., 0])

    # Expand changed_frames by 3 frames for Savitzky-Golay velocity
    ch_vel = pd.Series(changed_frames.astype(np.int8)).rolling(7, center=True, min_periods=1).max().values > 0
    fm = tr_c.balon_visible & ch_vel & np.isfinite(B[:, 0])
    idx = np.flatnonzero(fm)
    n = len(idx)
    log(f"recomputing ball features on {n} changed ball-visible frames...")

    vb = featlib.velocities(B)
    vb[~(np.hypot(vb[:, 0], vb[:, 1]) <= VMAX_BALL)] = np.nan
    vp = featlib.velocities(P)
    bad = ~(np.hypot(vp[..., 0], vp[..., 1]) <= VMAX_PLAYER)
    vp[bad] = 0

    Pi, Bi, vpi = P[idx], B[idx], vp[idx]
    vbi = vb[idx]
    vbi0 = np.where(np.isfinite(vbi), vbi, 0)
    vis = vis_p[idx]
    isH, isA = team_slot == H, team_slot == A
    rel = Bi[:, None, :] - Pi
    d = np.hypot(rel[..., 0], rel[..., 1])
    dinf = np.where(np.isfinite(d), d, np.inf)

    fams = {}
    # FB1 ball_pressure
    cols, names = [], []
    dk = {}
    for k, m, t in ((H, isH, "H"), (A, isA, "A")):
        dd = np.sort(np.where(m[None, :], dinf, np.inf), 1)[:, :2]
        dk[k] = dd
        for r in (3, 5, 10):
            cols.append((np.where(m[None, :], dinf, np.inf) < r).sum(1))
            names.append(f"n{r}_{t}")
        cols += [np.minimum(dd[:, 0], 100), np.minimum(dd[:, 1], 100)]
        names += [f"d1_{t}", f"d2_{t}"]
    cols.append(np.minimum(dk[H][:, 0], 100) - np.minimum(dk[A][:, 0], 100))
    names.append("dmin_H_minus_A")
    cols.append(cols[names.index("n5_A")] - cols[names.index("n5_H")])
    names.append("n5_A_minus_H")
    fams["ball_pressure"] = np.column_stack(cols).astype(np.float32)

    # FB2 ball_structure
    x = Pi[..., 0]
    bx, by = Bi[:, 0], Bi[:, 1]
    out_m = {}
    for k, m in ((H, isH), (A, isA)):
        xk = np.where(m[None, :] & vis, x, np.nan)
        has = np.isfinite(xk).any(1)
        gk = np.nanargmin(np.where(has[:, None], xk, 0), 1) if k == H else np.nanargmax(np.where(has[:, None], xk, 0), 1)
        o = m[None, :] & vis
        o[np.arange(n), gk] = False
        out_m[k] = o
    cols = []
    for k, t in ((H, "H"), (A, "A")):
        xo = np.where(out_m[k], x, np.nan)
        defl = np.nanmin(xo, 1) if k == H else np.nanmax(xo, 1)
        cen = np.nanmean(xo, 1)
        gs = (out_m[k] & ((x < bx[:, None]) if k == H else (x > bx[:, None]))).sum(1)
        cols += [bx - defl, bx - cen, gs]
    cols += [np.hypot(bx, by - W_PITCH / 2), np.hypot(L_PITCH - bx, by - W_PITCH / 2)]
    sd = np.full((n, 2), np.nan, np.float32)
    for r in range(n):
        for k in (H, A):
            pts = Pi[r, out_m[k][r]]
            if len(pts) < 3:
                continue
            try:
                eq = ConvexHull(pts).equations
            except QhullError:
                continue
            sd[r, k] = (eq[:, 0] * bx[r] + eq[:, 1] * by[r] + eq[:, 2]).max()
    cols += [sd[:, 0], sd[:, 1], (sd[:, 0] <= 0).astype(np.float32), (sd[:, 1] <= 0).astype(np.float32),
             sd[:, 0] - sd[:, 1]]
    fams["ball_structure"] = np.column_stack(cols).astype(np.float32)

    # kinematics
    close = ((vpi - vbi0[:, None, :]) * rel).sum(-1) / np.maximum(d, 1e-3)
    ttc = np.where(close > 0, d / close, np.inf)
    ttc[~np.isfinite(d) | ~np.isfinite(close)] = np.inf
    close = np.where(np.isfinite(close), close, -np.inf)
    ball_speed = np.hypot(vbi[:, 0], vbi[:, 1])

    icpt = np.full((n, S), np.inf, np.float32)
    tg = T_GRID
    for c0 in range(0, n, 2000):
        sl = slice(c0, c0 + 2000)
        s0 = np.hypot(vbi0[sl, 0], vbi0[sl, 1])
        e = np.where(s0[:, None] > 0, vbi0[sl] / np.maximum(s0, 1e-6)[:, None], 0)
        tt = np.minimum(tg[None, :], (s0 / BALL_DECEL)[:, None])
        s = s0[:, None] * tt - 0.5 * BALL_DECEL * tt ** 2
        bt = Bi[sl][:, None, :] + e[:, None, :] * s[..., None]
        q = Pi[sl] + vpi[sl] * T_REACT
        dd = bt[:, :, None, :] - q[:, None, :, :]
        reach = T_REACT + np.hypot(dd[..., 0], dd[..., 1]) / VMAX_ICPT
        margin = tg[None, :, None] - reach
        feas = margin >= 0
        hasf = feas.any(1)
        kk = feas.argmax(1)
        km1 = np.maximum(kk - 1, 0)
        m1 = np.take_along_axis(margin, kk[:, None, :], 1)[:, 0]
        m0 = np.take_along_axis(margin, km1[:, None, :], 1)[:, 0]
        frac = np.where(m1 > m0, -m0 / np.maximum(m1 - m0, 1e-6), 0)
        t_star = tg[km1] + (tg[kk] - tg[km1]) * np.clip(frac, 0, 1)
        t_star = np.where(hasf, t_star, np.maximum(tg[-1], reach[:, -1, :]))
        t_star[~vis[sl]] = np.inf
        icpt[sl] = t_star

    def tmin(a, m):
        return np.where(m[None, :], a, np.inf).min(1)

    def tmax(a, m):
        return np.where(m[None, :], a, -np.inf).max(1)

    # FB3 ball_space
    imin = icpt.min(1)
    arrival_team = np.where(np.isfinite(imin), team_slot[icpt.argmin(1)], np.nan)
    q = Pi + vpi * PC_REACT
    tau = PC_REACT + np.hypot(Bi[:, None, 0] - q[..., 0], Bi[:, None, 1] - q[..., 1]) / PC_VMAX
    tau = np.where(vis, tau, np.inf).astype(np.float32)
    ppcf = np.zeros((n, S), np.float32)
    tot = np.zeros(n, np.float32)
    k_sig = np.float32(np.pi / np.sqrt(3) / PC_SIGMA)
    for t in np.arange(PC_DT, PC_TMAX + 1e-9, PC_DT, dtype=np.float32):
        pint = 1.0 / (1.0 + np.exp(-k_sig * (t - tau)))
        dp = (1 - tot)[:, None] * pint * np.float32(PC_LAMBDA * PC_DT)
        ppcf += dp
        tot = ppcf.sum(1)
    pc_A = np.where(tot > 0, ppcf[:, isA].sum(1) / np.maximum(tot, 1e-6), np.nan)
    cpos_H = np.where(isH[None, :], np.clip(close, 0, None), 0).sum(1)
    cpos_A = np.where(isA[None, :], np.clip(close, 0, None), 0).sum(1)
    fams["ball_space"] = np.column_stack([arrival_team, pc_A, cpos_H, cpos_A, cpos_A - cpos_H]).astype(np.float32)

    # FB4 ball_graph
    nb = np.zeros((n, 2), np.float32)
    for r in range(n):
        v = np.flatnonzero(vis[r])
        pts = np.vstack([Pi[r, v], Bi[r]])
        try:
            tri = Delaunay(pts)
        except QhullError:
            nb[r] = np.nan
            continue
        ip, ix = tri.vertex_neighbor_vertices
        nbv = v[ix[ip[len(v)]:ip[len(v) + 1]]]
        nb[r, 0] = (team_slot[nbv] == H).sum()
        nb[r, 1] = (team_slot[nbv] == A).sum()
    lanes = np.zeros((n, 2), np.float32)
    lanes_frac = np.zeros((n, 2), np.float32)
    for k, m in ((H, isH), (A, isA)):
        ks, os_ = np.flatnonzero(m), np.flatnonzero(~m)
        dteam = np.where(m[None, :], dinf, np.inf)
        org = dteam.argmin(1)
        for c0 in range(0, n, 5000):
            sl = slice(c0, c0 + 5000)
            rr = np.arange(c0, min(c0 + 5000, n))
            O = Pi[rr, org[sl]]
            T = Pi[sl][:, ks].copy()
            T[org[sl][:, None] == ks[None, :]] = np.nan
            Q = Pi[sl][:, os_]
            seg = T - O[:, None, :]
            wv = Q - O[:, None, :]
            l2 = np.maximum((seg ** 2).sum(-1), 1e-6)
            s = np.clip(np.einsum("ckd,cmd->ckm", seg, wv) / l2[..., None], 0, 1)
            cx = seg[..., None, 0] * s - wv[:, None, :, 0]
            cy = seg[..., None, 1] * s - wv[:, None, :, 1]
            dist = np.hypot(cx, cy)
            dist = np.where(np.isfinite(dist), dist, np.inf)
            free = (dist > LANE_CLEAR).all(-1) & np.isfinite(T[..., 0])
            nt = np.isfinite(T[..., 0]).sum(1)
            lanes[sl, k] = free.sum(1)
            lanes_frac[sl, k] = np.where(nt > 0, free.sum(1) / np.maximum(nt, 1), np.nan)
    fams["ball_graph"] = np.column_stack([nb[:, 0], nb[:, 1], nb[:, 1] / np.maximum(nb.sum(1), 1),
                                          lanes[:, 0], lanes[:, 1], lanes[:, 1] - lanes[:, 0],
                                          lanes_frac[:, 0], lanes_frac[:, 1]]).astype(np.float32)

    # FB5 ball_motion
    cols = [vbi[:, 0], ball_speed]
    names = ["ball_vx_attack", "ball_speed"]
    for k, m, t in ((H, isH, "H"), (A, isA, "A")):
        cols += [np.log1p(np.minimum(tmin(ttc, m), 30)), np.minimum(tmin(icpt, m), 15),
                 np.clip(tmax(close, m), -20, 40)]
        names += [f"ttc_min_{t}", f"icpt_min_{t}", f"close_max_{t}"]
    cols.append(cols[names.index("icpt_min_H")] - cols[names.index("icpt_min_A")])
    cols.append(cols[names.index("ttc_min_H")] - cols[names.index("ttc_min_A")])
    bvx = vb[:, 0].astype(np.float64)
    for k, m, t in ((H, isH, "H"), (A, isA, "A")):
        cen = np.nanmean(np.where(m[None, :] & vis_p, P[..., 0], np.nan), 1)
        cvx = featlib.velocities(cen[:, None])[:, 0].astype(np.float64)
        cors = np.stack([_wcorr(bvx, _shift(cvx, -L), LL_WIN) for L in LL_LAGS], 1)
        ok = np.isfinite(cors).any(1)
        best = np.where(ok, np.nanargmax(np.where(np.isfinite(cors), cors, -9), 1), 0)
        lag_s = np.where(ok, np.array(LL_LAGS)[best] / FPS, np.nan)
        cbest = np.where(ok, cors[np.arange(N), best], np.nan)
        c0 = cors[:, LL_LAGS.index(0)]
        cols += [lag_s[idx], cbest[idx], c0[idx]]
    fams["ball_motion"] = np.column_stack(cols).astype(np.float32)

    # load_families concatenates in sorted filename order:
    # ball_graph, ball_motion, ball_pressure, ball_space, ball_structure
    order_fams = sorted(ms.BALL)
    patched_rows = np.concatenate([fams[k] for k in order_fams], axis=1)
    X_ball_new = X_ball_orig.copy()
    X_ball_new[idx] = patched_rows
    return X_ball_new


def main():
    m_v4 = rvlib.load_build("v4")
    periods = m_v4["periods"]
    featlib.PLAY = periods
    featlib.HALVES = periods

    tr = featlib.load_tracking()
    tr_c, changed, stats = clean_goalkeepers(tr, periods)
    play = featlib.play_mask(tr.n_frames)
    log(f"GK cleaning stats: {stats}")
    log(f"Total changed frames in play: {changed[play].sum()} / {play.sum()} ({changed[play].mean():.2%})")

    # 1) Compare pseudo-labels
    lab_orig = featlib.labels(tr)
    lab_clean = featlib.labels(tr_c)
    diff_near = (lab_orig["near_team"] != lab_clean["near_team"]) & play & tr.balon_visible
    diff_team = (lab_orig["team"] != lab_clean["team"]) & play
    log(f"Pseudo-label changes: near_team changed in {diff_near.sum()} ball-vis frames; "
        f"stable hold team changed in {diff_team.sum()} play frames ({diff_team.sum()/25:.1f}s)")

    # Read-only public window pseudo-label accuracy
    g = lab_orig["gt"]
    w_alive = np.zeros(len(g), bool)
    w_alive[LO:HI] = True
    w_alive &= (g < 2)
    acc_orig = np.mean(lab_orig["team"][w_alive] == g[w_alive])
    acc_clean = np.mean(lab_clean["team"][w_alive] == g[w_alive])
    log(f"Read-only public window pseudo-label accuracy: orig {acc_orig:.4f} vs clean {acc_clean:.4f}")

    # 2) Patch BALL features and run 5-seed OOF for P_ball
    X_ball_orig, _ = featlib.load_families(ms.BALL)
    X_ball_clean = patch_ball_features(tr_c, X_ball_orig, changed)

    from hmmlib import Ctx
    ctx_orig = Ctx()
    # Variant A: clean features, original pseudo-labels
    p_ball_feat = np.mean([ctx_orig.oof(X_ball_clean, seed=s) for s in ms.SEEDS], 0)
    # Variant B: clean features + clean pseudo-labels (both P_ball and P_free)
    ctx_clean = copy.copy(ctx_orig)
    ctx_clean.lab = lab_clean
    ctx_clean.prior = float(np.mean(lab_clean["team"][lab_clean["train"]] == 1))
    p_ball_full = np.mean([ctx_clean.oof(X_ball_clean, seed=s) for s in ms.SEEDS], 0)
    X_free, _ = featlib.load_families(ms.FREE)
    p_free_full = np.mean([ctx_clean.oof(X_free, seed=s) for s in ms.SEEDS], 0)
    del X_free

    # Compare OOF AUC / acc on train mask (against both orig and clean targets)
    tr_m = lab_orig["train"] & lab_clean["train"]
    for model_name, pb, pf in [
        ("v4 (orig)", m_v4["p_ball"], m_v4["p_free"]),
        ("clean_feat (orig labels)", p_ball_feat, m_v4["p_free"]),
        ("clean_full (clean labels)", p_ball_full, p_free_full),
    ]:
        auc_b_o = roc_auc_score(lab_orig["team"][tr_m] == 1, pb[tr_m])
        auc_b_c = roc_auc_score(lab_clean["team"][tr_m] == 1, pb[tr_m])
        auc_f_o = roc_auc_score(lab_orig["team"][tr_m] == 1, pf[tr_m])
        auc_f_c = roc_auc_score(lab_clean["team"][tr_m] == 1, pf[tr_m])
        log(f"OOF [{model_name:25s}]: P_ball AUC (orig/clean)={auc_b_o:.4f}/{auc_b_c:.4f} | "
            f"P_free AUC (orig/clean)={auc_f_o:.4f}/{auc_f_c:.4f}")

    # 3) Inspect the exact subset where the ball is < 3m from the wrong-end GK slot
    xy_or = featlib.oriented_xy(tr)
    bm = featlib.oriented_ball(tr)
    s45_at_H = play & np.isfinite(xy_or[:, 45, 0]) & (xy_or[:, 45, 0] < 35.0)
    s23_at_A = play & np.isfinite(xy_or[:, 23, 0]) & (xy_or[:, 23, 0] > L_PITCH - 35.0)
    b_near_45_H = s45_at_H & (np.hypot(bm[:, 0] - xy_or[:, 45, 0], bm[:, 1] - xy_or[:, 45, 1]) < 3.0)
    b_near_23_A = s23_at_A & (np.hypot(bm[:, 0] - xy_or[:, 23, 0], bm[:, 1] - xy_or[:, 23, 1]) < 3.0)

    p_free = m_v4["p_free"]
    p_vis_feat = ms._sigmoid(ms._logit(p_ball_feat) + ms._logit(p_free) - ms._logit(m_v4["prior"]))
    p_vis_ball_only = ms._sigmoid(ms._logit(p_ball_full) + ms._logit(p_free) - ms._logit(ctx_clean.prior))
    p_vis_full = ms._sigmoid(ms._logit(p_ball_full) + ms._logit(p_free_full) - ms._logit(ctx_clean.prior))

    pred_v4 = rvlib.decode(m_v4, m_v4["bv"])
    pred_feat = rvlib.decode(m_v4, m_v4["bv"], p_vis=p_vis_feat)
    pred_ball_only = rvlib.decode(m_v4, m_v4["bv"], p_vis=p_vis_ball_only, prior=ctx_clean.prior)
    pred_full = rvlib.decode(m_v4, m_v4["bv"], p_vis=p_vis_full, p_free=p_free_full, prior=ctx_clean.prior)

    log("\n=== Local subset: Ball < 3m from H GK while slot 45 is at H goal (n = %d, %.1fs) ==="
        % (b_near_45_H.sum(), b_near_45_H.sum() / 25.0))
    for name, pb, pf, pv, pr in [
        ("v4 (orig)", m_v4["p_ball"], m_v4["p_free"], m_v4["p_vis"], pred_v4),
        ("clean_feat", p_ball_feat, m_v4["p_free"], p_vis_feat, pred_feat),
        ("clean_ball", p_ball_full, m_v4["p_free"], p_vis_ball_only, pred_ball_only),
        ("clean_full", p_ball_full, p_free_full, p_vis_full, pred_full),
    ]:
        log(f"  {name:12s}: P_ball(A)={np.nanmean(pb[b_near_45_H]):.3f}  "
            f"P_free(A)={np.nanmean(pf[b_near_45_H]):.3f}  "
            f"P_vis(A)={np.nanmean(pv[b_near_45_H]):.3f}  "
            f"decoded H={(pr[b_near_45_H]==0).mean():.2f} A={(pr[b_near_45_H]==1).mean():.2f} D={(pr[b_near_45_H]==2).mean():.2f}")

    log("\n=== Local subset: Ball < 3m from A GK while slot 23 is at A goal (n = %d, %.1fs) ==="
        % (b_near_23_A.sum(), b_near_23_A.sum() / 25.0))
    for name, pb, pf, pv, pr in [
        ("v4 (orig)", m_v4["p_ball"], m_v4["p_free"], m_v4["p_vis"], pred_v4),
        ("clean_feat", p_ball_feat, m_v4["p_free"], p_vis_feat, pred_feat),
        ("clean_ball", p_ball_full, m_v4["p_free"], p_vis_ball_only, pred_ball_only),
        ("clean_full", p_ball_full, p_free_full, p_vis_full, pred_full),
    ]:
        log(f"  {name:12s}: P_ball(A)={np.nanmean(pb[b_near_23_A]):.3f}  "
            f"P_free(A)={np.nanmean(pf[b_near_23_A]):.3f}  "
            f"P_vis(A)={np.nanmean(pv[b_near_23_A]):.3f}  "
            f"decoded H={(pr[b_near_23_A]==0).mean():.2f} A={(pr[b_near_23_A]==1).mean():.2f} D={(pr[b_near_23_A]==2).mean():.2f}")

    # 4) Global match impact
    log("\n=== Global full-match impact ===")
    for name, pr in [("clean_feat", pred_feat), ("clean_ball", pred_ball_only), ("clean_full", pred_full)]:
        diff = (pr != pred_v4) & play
        rate = rvlib.poss_per_min(pr, periods)
        f1_vs_v4 = rvlib.spell_f1(pred_v4, pr)
        # Public window read-only verification
        gt_pub = g.copy()
        f1_pub = rvlib.spell_f1(gt_pub, pr)
        f1_pub_v4 = rvlib.spell_f1(gt_pub, pred_v4)
        log(f"  {name:12s}: differs from v4 on {diff.sum():4d} frames ({diff.sum()/25:5.1f}s, {diff[play].mean():.2%}) | "
            f"spellF1(vs v4)={f1_vs_v4:.4f} | rate={rate:.2f}/min (v4={rvlib.poss_per_min(pred_v4, periods):.2f}) | "
            f"pub window spellF1={f1_pub:.4f} (v4={f1_pub_v4:.4f})")


if __name__ == "__main__":
    main()
