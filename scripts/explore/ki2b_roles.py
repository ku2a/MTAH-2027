"""KI2b (part 1): slot-agnostic role imputation (R) and a BAR-ATH-like corruption of the DFL players (sim).

R (role imputation). Input: the degraded player array (N, S, 2) and the team of each column. Only the SET of
visible positions of a team in a frame is used; the column (slot id) of a player is never read.
  1. Own goal side per team and period segment: for each side s in {0, L} count the frames in which the team's
     visible player closest to s lies inside that side's penalty area (|x - s| <= 16.5 m, |y - W/2| <= 20.16 m).
     The side with more such frames is the own goal (ties -> x = 0). Pooled over the segment, no per-slot stats.
  2. Goalkeeper role (role 0): the visible player closest to own goal, if inside the penalty area of that goal.
     If there is none, role 0 is not assigned (it is imputed).
  3. Role template T (11 x 2, relative to the centroid of the 11). Estimated from the degraded data only, per
     team, per 5-min window of a period segment, from frames in which exactly 11 players of the team are visible
     (every 5th such frame). Init: GK (role 0) = rule of step 2, outfield roles 1..10 ordered by x. Then 3 rounds:
     Hungarian assignment of the points to roles (GK forced), template = mean relative position per role.
     Windows with < 60 such frames fall back to the segment, then to the whole match.
  4. Per frame: translation t = mean of the visible points (start), then 4 rounds of Hungarian
     (scipy linear_sum_assignment, cost = Euclidean distance to T_r + t) with t = mean(P - T) over assigned pairs.
     Visible points keep their observed positions and are written into their role column. Unassigned roles
     (missing players) are placed at T_r + t, where t is the 1 s centred moving mean of the per-frame translation
     (forward/backward filled over frames with no visible player of the team). More than 11 visible (duplicates):
     only the best 11 by assignment are used, the rest is dropped. Output: exactly 11 finite positions per team
     per frame, in the first 11 columns of that team (column = role index).

sim (BAR-ATH-like corruption on top of the standard degradation). Rates from exp-073 (out/explore/ki0/summary.csv).
  (i) short dropouts: M random 1-5 s spells (25-125 frames) inside visible runs of random columns, M calibrated
      so that ~40% of the column-level gaps (NaN spells between two visible frames of the same column) are 1-5 s.
  (ii) ID fragmentation: each reappearance after a gap gets a NEW column with p = 0.27 (or is forced to if its
      column is taken); new columns are the team's spare columns (arrays widened to 2 x S, spare column = S + j).
  (iii) duplicates: 2 s segments (50 frames) chosen with p = 0.09 (team 0, home) / 0.045 (team 1, away); in each,
      one random visible player of that team is copied into a spare column with a N(0, 1 m) offset (per segment)
      for the frames in which he is visible.
Every output column keeps an origin (the true slot it came from) for scoring only; origin is never an input.

Stages:
    python scripts/explore/ki2b_roles.py selftest GID    shuffle invariance of R, GK-rule rate, sim rates (aggregates)
Only aggregates are printed.
"""
import os
import resource
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "scripts", "explore"))
sys.path.insert(0, os.path.join(ROOT, "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import linear_sum_assignment  # noqa: E402

FPS = 25
ROLES = 11
WIN = 5 * 60 * FPS
TMPL_STEP = 5
TMPL_MIN = 60
SMOOTH = 25
PEN_DEPTH = 16.5
PEN_HALF = 20.16
SIM_TARGET = 0.40
SIM_P_SWITCH = 0.27
SIM_P_DUP = {0: 0.09, 1: 0.045}
SIM_DUP_SEG = 50
SIM_DUP_SD = 1.0
SIM_DROP = (25, 125)  # frames = 1 s .. 5 s
T0 = time.time()


def peak_rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def _runs(v):
    """Inclusive (start, end) index arrays of the True runs of a 1-D bool array."""
    d = np.diff(np.r_[0, v.astype(np.int8), 0])
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1


def _segments(period):
    """Per frame: segment id (run of equal period value) and window id inside the segment (WIN frames)."""
    period = np.asarray(period)
    N = len(period)
    change = np.r_[True, period[1:] != period[:-1]]
    seg = np.cumsum(change) - 1
    starts = np.flatnonzero(change)
    seg_start = starts[seg]
    win = (np.arange(N) - seg_start) // WIN
    return seg, win, starts, np.r_[starts[1:], N]


# ----------------------------------------------------------------------------- R
def own_sides(xy, cols, seg, pitch):
    """Per segment: (own goal x in {0, L}, relative margin) of the team with columns `cols`.
    Own side = the side whose closest visible player sits in the penalty area in more frames."""
    L, W = pitch
    out = {}
    for s in np.unique(seg):
        idx = np.flatnonzero(seg == s)
        X = xy[idx][:, cols, 0]
        Y = xy[idx][:, cols, 1]
        ok = np.isfinite(X)
        rows = np.arange(len(idx))
        counts = {}
        for side in (0.0, L):
            d = np.where(ok, np.abs(X - side), np.inf)
            i = np.argmin(d, 1)
            dm = d[rows, i]
            ym = Y[rows, i]
            inpen = np.isfinite(dm) & (dm <= PEN_DEPTH) & (np.abs(ym - W / 2) <= PEN_HALF)
            counts[side] = int(inpen.sum())
        out[int(s)] = (0.0 if counts[0.0] >= counts[L] else L,
                       abs(counts[0.0] - counts[L]) / max(1, counts[0.0] + counts[L]))
    return out


def _gk_index(P, own_x, W):
    """Index of the goalkeeper candidate (closest to own goal, inside its penalty area) or -1."""
    if own_x is None or len(P) == 0:
        return -1
    d = np.abs(P[:, 0] - own_x)
    i = int(np.lexsort((np.abs(P[:, 1] - W / 2), d))[0])  # ties: nearer the centre line (order-free)
    if d[i] <= PEN_DEPTH and abs(P[i, 1] - W / 2) <= PEN_HALF:
        return i
    return -1


def _assign_rel(P, T, gk):
    """Assignment of zero-mean points P (n,2) to template roles: GK (index gk, if >= 0) forced to role 0,
    outfield points to roles 1..10 (Hungarian on Euclidean distance). Returns role per point (-1 none)."""
    n = len(P)
    ro = -np.ones(n, np.int64)
    if gk >= 0:
        ro[gk] = 0
    rest = np.array([i for i in range(n) if i != gk], np.int64)
    if len(rest):
        roles = np.arange(1, ROLES)
        cost = np.linalg.norm(P[rest][:, None, :] - T[roles][None, :, :], axis=2)
        r_i, c_i = linear_sum_assignment(cost)
        ro[rest[r_i]] = roles[c_i]
    return ro


def _assign_abs(P, T, own_x, W):
    """Online assignment for one frame: visible points P (n,2) absolute, template T (11,2) zero-mean.
    Returns (role per point, final translation t or None when n == 0)."""
    n = len(P)
    if n == 0:
        return -np.ones(0, np.int64), None
    gk = _gk_index(P, own_x, W)
    ro = -np.ones(n, np.int64)
    if gk >= 0:
        ro[gk] = 0
    rest = np.array([i for i in range(n) if i != gk], np.int64)
    t = P.mean(0)
    if len(rest) == 0:
        return ro, t
    roles = np.arange(1, ROLES)
    for _ in range(4):
        cost = np.linalg.norm(P[rest][:, None, :] - (T[roles][None, :, :] + t), axis=2)
        r_i, c_i = linear_sum_assignment(cost)
        pts, rl = rest[r_i], roles[c_i]
        diff = P[pts] - T[rl]
        if gk >= 0:
            diff = np.vstack([diff, (P[gk] - T[0])[None]])
        t = diff.mean(0)
    ro[pts] = rl
    return ro, t


def _templates(xy, cols, seg, win, own, pitch):
    """Role templates per (segment, window). Estimated from frames with exactly 11 visible players of the
    team (every TMPL_STEP-th). Window -> segment -> match fallback when a window has < TMPL_MIN such frames."""
    L, W = pitch
    n_vis = np.isfinite(xy[:, cols, 0]).sum(1)
    exact = np.flatnonzero(n_vis == ROLES)[::TMPL_STEP]

    def estimate(frames):
        data = []
        for t in frames:
            Pa = xy[t, cols][np.isfinite(xy[t, cols, 0])].astype(np.float64)
            gk = _gk_index(Pa, own[int(seg[t])][0], W)
            data.append((Pa - Pa.mean(0), gk))
        P0, gk0 = data[0]
        T = np.zeros((ROLES, 2))
        order = [k for k in np.lexsort((P0[:, 1], P0[:, 0])) if k != gk0]
        T[1:] = P0[order[:ROLES - 1]]
        if gk0 >= 0:
            T[0] = P0[gk0]
        T -= T.mean(0)
        for _ in range(3):
            sums = np.zeros((ROLES, 2))
            cnt = np.zeros(ROLES)
            for P, gk in data:
                ro = _assign_rel(P, T, gk)
                for i, r in enumerate(ro):
                    if r >= 0:
                        sums[r] += P[i]
                        cnt[r] += 1
            newT = np.where(cnt[:, None] > 0, sums / np.maximum(cnt, 1)[:, None], T)
            T = newT - newT.mean(0)
        return T

    global_T = estimate(exact) if len(exact) >= TMPL_MIN else None
    keys = {}
    for s in np.unique(seg):
        fr_seg = exact[seg[exact] == s]
        seg_T = estimate(fr_seg) if len(fr_seg) >= TMPL_MIN else None
        for w in np.unique(win[seg == s]):
            fr = fr_seg[win[fr_seg] == w]
            T = estimate(fr) if len(fr) >= TMPL_MIN else None
            keys[(int(s), int(w))] = T if T is not None else (seg_T if seg_T is not None else global_T)
    if global_T is None:
        raise ValueError("not enough exact-11 frames to estimate a role template")
    return keys


def impute_roles(xy, team, period, pitch):
    """R. xy (N, S, 2) degraded positions, team (S,), period (N,), pitch (L, W).
    Returns out (N, S, 2) float32 (role r of team k in column cols_k[r], cols_k = first 11 columns of the team,
    NaN elsewhere), imp (N, S) bool (True where that role was imputed), info (aggregates)."""
    L, W = pitch
    N, S, _ = xy.shape
    team = np.asarray(team).astype(np.int8)
    seg, win, _, _ = _segments(period)
    out = np.full((N, S, 2), np.nan, np.float32)
    imp = np.zeros((N, S), bool)
    info = dict(imputed_roles=0, tmpl_fallback=0, side_margin=[], sides={})
    for k in (0, 1):
        cols = np.flatnonzero(team == k)
        out_cols = cols[:ROLES]
        own = own_sides(xy, cols, seg, pitch)
        info["side_margin"].append(float(np.mean([own[s][1] for s in own])))
        info["sides"][k] = {int(s): own[s][0] for s in own}
        keys = _templates(xy, cols, seg, win, own, pitch)
        tr_t = np.full((N, 2), np.nan)
        pos_vis = np.full((N, ROLES, 2), np.nan)
        T_frame = np.zeros((N, ROLES, 2))
        assigned = np.zeros((N, ROLES), bool)
        for t in range(N):
            P = xy[t, cols][np.isfinite(xy[t, cols, 0])].astype(np.float64)
            s_ = int(seg[t])
            T = keys.get((s_, int(win[t])))
            if T is None:
                info["tmpl_fallback"] += 1
                T = np.zeros((ROLES, 2))
            T_frame[t] = T
            ro, tt = _assign_abs(P, T, own[s_][0], W)
            if tt is not None:
                tr_t[t] = tt
                for i, r in enumerate(ro):
                    if r >= 0:
                        pos_vis[t, r] = P[i]
                        assigned[t, r] = True
        # translation: forward/backward fill over frames without visible players, then 1 s centred mean
        df = pd.DataFrame(tr_t).ffill().bfill()
        sm = np.nan_to_num(df.rolling(SMOOTH, center=True, min_periods=1).mean().values, nan=0.0)
        imp_pos = T_frame + sm[:, None, :]
        for r in range(ROLES):
            miss = ~assigned[:, r]
            out[:, out_cols[r]] = np.where(miss[:, None], imp_pos[:, r], pos_vis[:, r]).astype(np.float32)
            imp[:, out_cols[r]] = miss
            info["imputed_roles"] += int(miss.sum())
    info["side_margin"] = float(np.mean(info["side_margin"]))
    return out, imp, info


# ----------------------------------------------------------------------------- sim
def _gap_lengths(vis):
    """Column-level gap lengths (frames): NaN spells strictly between two visible frames of one column."""
    gaps = []
    for c in range(vis.shape[1]):
        s, e = _runs(vis[:, c])
        if len(s) > 1:
            gaps.append(s[1:] - e[:-1] - 1)
    return np.concatenate(gaps) if gaps else np.zeros(0, int)


def _share_1_5(g):
    return float(np.mean((g >= SIM_DROP[0]) & (g <= SIM_DROP[1]))) if len(g) else float("nan")


def _dropouts(base_vis, M, rng):
    """Apply M short spells (25-125 frames) inside visible runs. Returns new visibility matrix."""
    vis = base_vis.copy()
    if M <= 0:
        return vis
    N, S = vis.shape
    cs = np.zeros((N + 1, S), np.int64)
    cs[1:] = np.cumsum(vis, 0)
    K = 4 * M
    t = rng.integers(1, N - SIM_DROP[1] - 2, K)
    j = rng.integers(0, S, K)
    D = rng.integers(SIM_DROP[0], SIM_DROP[1] + 1, K)
    end = t + D  # exclusive end of the spell is end (frames t..end-1)
    good = vis[t, j] & ((cs[end + 1, j] - cs[t - 1, j]) == (D + 2))
    idx = np.flatnonzero(good)[:M]
    for a in idx:
        vis[t[a]:end[a], j[a]] = False
    return vis


def _pick_spare(cands, occ, a, b, last_end, rng):
    """Free spare column over frames a..b, least recently used first (random among ties); None if none."""
    free = [c for c in cands if not occ[c, a:b + 1].any()]
    if not free:
        return None
    rng.shuffle(free)
    return min(free, key=lambda c: last_end[c])


def _fragment(vis, xy_base, team, rng, stats):
    """ID fragmentation. vis (N,S) after dropouts. Returns xy2 (N,2S,2), origin (N,2S), occ (2S,N)."""
    N, S = vis.shape
    C = 2 * S
    spare = {k: [S + j for j in range(S) if team[j] == k] for k in (0, 1)}
    occ = np.zeros((C, N), bool)
    last_end = np.full(C, -1)
    xy2 = np.full((N, C, 2), np.nan, np.float32)
    origin = np.full((N, C), -1, np.int32)
    for j in range(S):
        s_all, e_all = _runs(vis[:, j])
        cur = j
        for r in range(len(s_all)):
            a, b = int(s_all[r]), int(e_all[r])
            if r >= 1:
                stats["reapp"] += 1
                want = rng.random() < SIM_P_SWITCH
                blocked = occ[cur, a:b + 1].any()
                if want or blocked:
                    c = _pick_spare(spare[int(team[j])], occ, a, b, last_end, rng)
                    if c is not None:
                        cur = int(c)
                        stats["switch"] += 1
                    elif blocked:
                        stats["lost"] += 1
                        continue
            xy2[a:b + 1, cur] = xy_base[a:b + 1, j]
            origin[a:b + 1, cur] = j
            occ[cur, a:b + 1] = True
            last_end[cur] = b
    return xy2, origin, occ, last_end


def _duplicates(xy2, origin, occ, xy_base, vis, team, rng, stats, last_end):
    N = xy2.shape[0]
    S = vis.shape[1]
    spare = {k: [S + j for j in range(S) if team[j] == k] for k in (0, 1)}
    for k in (0, 1):
        dup_mask = np.zeros(N, bool)
        segs = np.arange(0, N, SIM_DUP_SEG)
        pick = segs[rng.random(len(segs)) < SIM_P_DUP[k]]
        for s0 in pick:
            s1 = min(s0 + SIM_DUP_SEG, N)
            cand = np.flatnonzero(vis[s0:s1][:, team == k].any(1)) + s0
            if len(cand) == 0:
                continue
            t0 = int(cand[rng.integers(len(cand))])
            js = np.flatnonzero((team == k) & vis[t0])
            j = int(js[rng.integers(len(js))])
            F = s0 + np.flatnonzero(vis[s0:s1, j])
            if len(F) == 0:
                continue
            free = [c_ for c_ in spare[k] if not occ[c_, F].any()]
            if not free:
                stats["dup_no_column"] += 1
                continue
            rng.shuffle(free)
            c = int(min(free, key=lambda c_: last_end[c_]))
            last_end[c] = int(F[-1])
            off = rng.normal(0.0, SIM_DUP_SD, 2)
            xy2[F, c] = (xy_base[F, j] + off).astype(np.float32)
            origin[F, c] = j
            occ[c, F] = True
            dup_mask[F] = True
            stats["dup_segments"] += 1
        stats[f"dup_frames_team{k}"] = int(dup_mask.sum())
    return xy2, origin


def sim_corrupt(xy_d, team, seed, target=SIM_TARGET, max_iter=10, verbose=False):
    """Corrupted copy of the degraded array xy_d (N, S, 2). Returns dict(xy, origin, team, stats)."""
    team = np.asarray(team).astype(np.int8)
    N, S, _ = xy_d.shape
    base_vis = np.isfinite(xy_d[..., 0])
    team2 = np.r_[team, team].astype(np.int8)
    M = 0
    best = None
    for it in range(max_iter):
        rng = np.random.default_rng(seed)
        vis = _dropouts(base_vis, M, rng)
        stats = dict(reapp=0, switch=0, lost=0, dup_segments=0, dup_no_column=0, dropouts=M)
        xy2, origin, occ, last_end = _fragment(vis, xy_d, team, rng, stats)
        xy2, origin = _duplicates(xy2, origin, occ, xy_d, vis, team, rng, stats, last_end)
        g = _gap_lengths(np.isfinite(xy2[..., 0]))
        share = _share_1_5(g)
        if verbose:
            print(f"  calib iter {it}: M={M} share_1_5={share:.4f} gaps={len(g)}", flush=True)
        if best is None or abs(share - target) < abs(best[1] - target):
            best = (M, share, len(g))
        if abs(share - target) <= 0.01 or share >= target and M == 0:
            break
        G = len(g)
        M = max(0, int(round(M + (target - share) * G / (1 - target))))
    # final build with the best M (same random stream as the calibration iteration that produced it)
    M = best[0]
    rng = np.random.default_rng(seed)
    vis = _dropouts(base_vis, M, rng)
    stats = dict(reapp=0, switch=0, lost=0, dup_segments=0, dup_no_column=0, dropouts=M)
    xy2, origin, occ, last_end = _fragment(vis, xy_d, team, rng, stats)
    xy2, origin = _duplicates(xy2, origin, occ, xy_d, vis, team, rng, stats, last_end)
    g = _gap_lengths(np.isfinite(xy2[..., 0]))
    stats["gap_share_1_5"] = _share_1_5(g)
    stats["gaps"] = int(len(g))
    stats["switch_share"] = stats["switch"] / max(1, stats["reapp"])
    stats["dup_share_team0"] = stats.get("dup_frames_team0", 0) / N
    stats["dup_share_team1"] = stats.get("dup_frames_team1", 0) / N
    vis2 = np.isfinite(xy2[..., 0])
    per_team = []
    for k in (0, 1):
        n = vis2[:, team2 == k].sum(1)
        per_team.append(float(np.mean(n > ROLES)))
        stats[f"gt11_share_team{k}"] = per_team[-1]
        stats[f"max_team{k}"] = int(n.max())
    return dict(xy=xy2, origin=origin, team=team2, stats=stats)


def visible_identity(xy2, origin, S):
    """(N, S) bool: true slot visible in the (corrupted) array, via origin. Used for scoring only."""
    N = xy2.shape[0]
    vis = np.zeros((N, S), bool)
    r, c = np.nonzero(np.isfinite(xy2[..., 0]) & (origin >= 0))
    vis[r, origin[r, c]] = True
    return vis


# ----------------------------------------------------------------------------- selftest
def selftest(gid):
    import dfl_lib
    import exp057_dfl_inputs as e57
    from deadlib import truncate_like
    from exp026_v5 import barath_inputs
    from exp026_metrica_features import periods_of  # noqa: F401
    i = dfl_lib.MATCHES.index(gid)
    g = dfl_lib.load_game(gid)
    pitch = tuple(float(v) for v in g.info["pitch"])
    xy_s = e57.smooth_players(g.xy)
    _, counts = barath_inputs()
    xy_d = truncate_like(xy_s, np.asarray(counts), block=250, rng=np.random.default_rng(1000 + i))
    team = np.asarray(g.team)
    period = np.asarray(g.period)
    t0 = time.time()
    out, imp, info = impute_roles(xy_d, team, period, pitch)
    print(f"R {gid}: {time.time() - t0:.0f}s, side margin {info['side_margin']:.3f}, "
          f"template fallbacks {info['tmpl_fallback']}, imputed roles {info['imputed_roles']}")
    for k in (0, 1):
        cols = np.flatnonzero(team == k)[:ROLES]
        n = np.isfinite(out[:, cols, 0]).sum(1)
        print(f"  team {k}: finite role positions per frame min/max {n.min()}/{n.max()}")
    print("  own goal x per segment (team: {segment: x}):", info["sides"])
    # shuffle invariance: permute the columns of each team independently per frame
    rng = np.random.default_rng(7)
    xy_sh = xy_d.copy()
    for k in (0, 1):
        cols = np.flatnonzero(team == k)
        for t in range(0, len(xy_d), 1):
            p = rng.permutation(len(cols))
            xy_sh[t, cols] = xy_d[t, cols[p]]
    out_sh, imp_sh, _ = impute_roles(xy_sh, team, period, pitch)
    same = np.allclose(out, out_sh, equal_nan=True, atol=1e-3)
    print(f"  shuffle invariance (per-frame column permutation): identical role output = {same}, "
          f"max abs diff {np.nanmax(np.abs(out - out_sh)):.2e} m")
    sim = sim_corrupt(xy_d, team, seed=7000 + i, verbose=True)
    print("  sim stats:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in sim["stats"].items()})
    print(f"peak RSS {peak_rss():.0f} MB, wall {time.time() - T0:.0f}s")


def main(argv):
    if not argv:
        raise SystemExit(__doc__)
    if argv[0] == "selftest":
        selftest(argv[1])
    else:
        raise SystemExit(f"unknown stage {argv[0]}")


if __name__ == "__main__":
    main(sys.argv[1:])
