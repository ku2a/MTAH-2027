"""EDA of the DFL/IDSSE ball track (g.ball, g.ball_z, g.ball_speed, g.status) over the 7 matches,
compared with BAR-ATH (visibility inside the public window, aggregates only).

Measures, per match and then min-max over the 7:
  - completeness: finite ball share, frozen stretches (ball identical to the previous frame) split by status,
    share of alive frames in constant-velocity runs (upper bound of interpolation);
  - dead-ball position: inside/outside pitch, signed distance to the nearest boundary, centre-spot share,
    first vs last frame of every D episode;
  - ball out of the pitch while alive and ball inside while dead: shares and run durations;
  - height z: percentiles, share above 1 m and 2.5 m, alive vs dead;
  - speed: provider S vs finite differences (2D and 3D, raw and smoothed over +-2 frames), teleports
    (> 40 m/s implied), relocation at D -> alive and alive -> D transitions;
  - ball vs nearest player (any slot): percentiles and shares within 1 m / 2 m, hard-case shares for a
    broadcast detector (z > 2 m, speed > 20 m/s, close to a player);
  - BAR-ATH: share of finite tr.ball per GT code (H, A, D) inside the public window (understanding only).

Run from the repo root:  uv run python scripts/explore/dfl_ball.py
Writes out/explore/dfl_eda/dfl_ball_metrics.csv. Uses one DFL match at a time (~2 GB max).
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dfl_lib import MATCHES, load_game  # noqa: E402

FPS = 25
DT_MS = 1000 // FPS  # 40 ms
OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                       "out", "explore", "dfl_eda")
os.makedirs(OUT_DIR, exist_ok=True)
warnings.filterwarnings("ignore", category=RuntimeWarning)


def pct(a, qs=(50, 90, 99)):
    """Percentiles of a 1-D array; NaN for an empty array (a plain np.percentile would raise)."""
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return [np.nan] * len(qs)
    return list(np.percentile(a, qs))


def mean_or_nan(mask_values):
    v = np.asarray(mask_values, float)
    return float(v.mean()) if v.size else np.nan


def true_runs(mask):
    """(start, stop_exclusive) of every maximal run of True in a boolean array."""
    d = np.diff(np.r_[0, mask.astype(np.int8), 0])
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def signed_boundary_distance(x, y, L, W):
    """Metres to the nearest pitch boundary: positive inside, negative (distance to the rectangle) outside."""
    inside = (x >= 0) & (x <= L) & (y >= 0) & (y <= W)
    d_in = np.minimum.reduce([x, L - x, y, W - y])
    ox = np.maximum.reduce([-x, x - L, np.zeros_like(x)])
    oy = np.maximum.reduce([-y, y - W, np.zeros_like(y)])
    return np.where(inside, d_in, -np.hypot(ox, oy)), inside


def analyse(gid):
    g = load_game(gid)
    L, W = g.info["pitch"]
    N = len(g.status)
    b = g.ball.astype(np.float64)
    z = g.ball_z.astype(np.float64)
    S = g.ball_speed.astype(np.float64)
    alive = g.status == 1
    dead = ~alive
    m = {"frames": N, "pitch_L": L, "pitch_W": W}

    # ------------------------------------------------------------------ steps (consecutive 40 ms frames only)
    valid = np.r_[False, np.diff(g.t_ms) == DT_MS]
    dxy = np.r_[np.zeros((1, 2)), np.diff(b, axis=0)]
    dz = np.r_[0.0, np.diff(z)]
    fd2 = np.where(valid, np.hypot(dxy[:, 0], dxy[:, 1]) * FPS, np.nan)
    fd3 = np.where(valid, np.sqrt(dxy[:, 0] ** 2 + dxy[:, 1] ** 2 + dz ** 2) * FPS, np.nan)
    # smoothed speed: displacement over +-2 frames divided by 4 frames (0.16 s)
    k = 2
    fd2s = np.full(N, np.nan)
    ok = np.zeros(N, bool)
    ok[k:N - k] = np.all(np.isfinite(b[2 * k:]) & np.isfinite(b[:N - 2 * k]), axis=1) \
        & (g.t_ms[2 * k:] - g.t_ms[:N - 2 * k] == 2 * k * DT_MS)
    fd2s[k:N - k][ok[k:N - k]] = (np.hypot(*(b[2 * k:] - b[:N - 2 * k]).T)
                                 * FPS / (2 * k))[ok[k:N - k]]

    # ------------------------------------------------------------------ A. completeness
    m["finite_xy_share"] = float(np.isfinite(b).all(1).mean())
    m["finite_z_share"] = float(np.isfinite(z).all())
    m["finite_S_share"] = float(np.isfinite(S).mean())
    same = valid & np.all(b == np.r_[b[:1], b[:-1]], axis=1)  # identical to previous frame
    m["frozen_share_all"] = float(same.mean())
    m["frozen_share_alive"] = mean_or_nan(same[alive])
    m["frozen_share_dead"] = mean_or_nan(same[dead])
    # stretches: k flagged steps = k+1 frames at the same position
    st, en = true_runs(same)
    lengths = (en - st) + 1
    stretch_alive = np.array([alive[s:e].mean() >= 0.5 for s, e in zip(st, en)], bool)
    keep = lengths >= 5
    for tag, sel in [("alive", keep & stretch_alive), ("dead", keep & ~stretch_alive)]:
        dur = lengths[sel] / FPS
        m[f"frozen_n_ge5s_{tag}"] = int(sel.sum())
        m[f"frozen_dur_s_p50_{tag}"], m[f"frozen_dur_s_max_{tag}"] = (
            (np.median(dur), dur.max()) if dur.size else (np.nan, np.nan))
    m["frozen_dur_s_p90_dead"] = pct(lengths[keep & ~stretch_alive] / FPS, (90,))[0]
    # constant-velocity runs while alive (upper bound: positions are quantised to 1 cm)
    d2 = np.r_[np.zeros((1, 2)), np.diff(dxy, axis=0)]
    cv = valid & np.r_[False, valid[1:]] & (np.hypot(*dxy.T) > 0.02) & (np.hypot(*d2.T) <= 0.02)
    cv &= alive
    st2, en2 = true_runs(cv)
    cov = np.zeros(N, bool)
    for s, e in zip(st2, en2):
        if e - s >= 4:
            cov[s:e + 1] = True
    m["alive_const_velocity_share"] = mean_or_nan(cov[alive])

    # ------------------------------------------------------------------ B. dead ball position
    sd, inside = signed_boundary_distance(b[:, 0], b[:, 1], L, W)
    centre = np.hypot(b[:, 0] - L / 2, b[:, 1] - W / 2) <= 1.0
    m["dead_inside_share"] = mean_or_nan(inside[dead])
    m["dead_centre1m_share"] = mean_or_nan(centre[dead])
    m["dead_sd_p10"], m["dead_sd_p50"] = pct(sd[dead], (10, 50))[:2]
    m["dead_within1m_boundary_share"] = mean_or_nan(np.abs(sd[dead]) <= 1.0)
    m["alive_inside_share"] = mean_or_nan(inside[alive])

    # D episodes: first and last frame
    d_st, d_en = true_runs(dead)
    m["D_episodes"] = len(d_st)
    dlen = (d_en - d_st) / FPS
    m["D_dur_s_p50"], m["D_dur_s_p90"] = pct(dlen, (50, 90))[:2]
    a_st, a_en = true_runs(alive)
    m["alive_run_s_p50"] = pct((a_en - a_st) / FPS, (50,))[0]
    first_i, last_i = d_st, d_en - 1
    m["Dfirst_inside_share"] = mean_or_nan(inside[first_i])
    m["Dlast_inside_share"] = mean_or_nan(inside[last_i])
    m["Dfirst_centre1m_share"] = mean_or_nan(centre[first_i])
    m["Dlast_centre1m_share"] = mean_or_nan(centre[last_i])
    m["Dfirst_sd_p50"] = pct(sd[first_i], (50,))[0]
    m["Dlast_sd_p50"] = pct(sd[last_i], (50,))[0]
    # the ball is held during a whole D episode: count episodes whose first and last frame differ
    m["D_episodes_ball_moved_share"] = mean_or_nan(np.hypot(*(b[last_i] - b[first_i]).T) > 0.01)

    # ------------------------------------------------------------------ C. out of pitch vs status
    out_alive = alive & ~inside
    in_dead = dead & inside
    m["out_while_alive_share"] = mean_or_nan(out_alive[alive])
    m["in_while_dead_share"] = mean_or_nan(in_dead[dead])
    out_any = ~inside
    m["P_D_given_out"] = mean_or_nan(dead[out_any])  # how predictive ball-outside-pitch is of status D
    m["P_D_given_in"] = mean_or_nan(dead[inside])
    for tag, mask in [("out_alive", out_alive), ("in_dead", in_dead)]:
        rs, re_ = true_runs(mask)
        dur = (re_ - rs) / FPS
        m[f"{tag}_runs"] = len(rs)
        m[f"{tag}_run_s_p50"], m[f"{tag}_run_s_p90"] = pct(dur, (50, 90))[:2]
        m[f"{tag}_run_s_max"] = dur.max() if dur.size else np.nan

    # ------------------------------------------------------------------ D. height
    for tag, mask in [("alive", alive), ("dead", dead)]:
        zz = z[mask]
        p50, p90, p99 = pct(zz, (50, 90, 99))
        m[f"z_{tag}_p50"], m[f"z_{tag}_p90"], m[f"z_{tag}_p99"] = p50, p90, p99
        m[f"z_{tag}_gt1_share"] = mean_or_nan(zz > 1)
        m[f"z_{tag}_gt2.5_share"] = mean_or_nan(zz > 2.5)
    m["z_zero_share"] = float(np.mean(z == 0))
    m["z_max"] = float(np.nanmax(z))

    # ------------------------------------------------------------------ E. speed
    ok_s = alive & np.isfinite(fd2) & np.isfinite(S)
    m["S_alive_p50"], m["S_alive_p90"] = pct(S[alive], (50, 90))[:2]
    m["S_dead_p50"], m["S_dead_p90"] = pct(S[dead], (50, 90))[:2]
    m["fd2_alive_p50"], m["fd2_alive_p90"] = pct(fd2[ok_s], (50, 90))[:2]
    m["fd3_alive_p50"], m["fd3_alive_p90"] = pct(fd3[ok_s], (50, 90))[:2]
    m["corr_S_fd2_alive"] = float(np.corrcoef(S[ok_s], fd2[ok_s])[0, 1])
    m["corr_S_fd3_alive"] = float(np.corrcoef(S[ok_s], fd3[ok_s])[0, 1])
    okk = ok_s & np.isfinite(fd2s) & (fd2s > 0)
    m["corr_S_fd2s_alive"] = float(np.corrcoef(S[okk], fd2s[okk])[0, 1])
    m["median_ratio_S_over_fd2_alive"] = float(np.median(S[ok_s & (fd2 > 0.5)] / fd2[ok_s & (fd2 > 0.5)]))
    m["median_abs_S_minus_fd3_alive"] = float(np.median(np.abs(S[ok_s] - fd3[ok_s])))
    m["share_abs_S_minus_fd3_lt2"] = mean_or_nan(np.abs(S[ok_s] - fd3[ok_s]) < 2)
    m["S_zero_alive_share"] = mean_or_nan(S[alive] == 0)
    tele = ok_s & (fd3 > 40)
    m["teleport_frames"] = int(tele.sum())
    m["teleport_share_alive_steps"] = mean_or_nan(tele[ok_s])
    # transitions
    d2a = np.flatnonzero(dead[:-1] & alive[1:] & valid[1:]) + 1   # first alive frame
    a2d = np.flatnonzero(alive[:-1] & dead[1:] & valid[1:]) + 1   # first dead frame
    disp_d2a = np.hypot(*dxy[d2a].T) if d2a.size else np.array([])
    disp_a2d = np.hypot(*dxy[a2d].T) if a2d.size else np.array([])
    m["D2A_n"], m["A2D_n"] = len(d2a), len(a2d)
    m["D2A_disp_p50"], m["D2A_disp_p90"] = pct(disp_d2a, (50, 90))[:2]
    m["D2A_disp_gt5m_share"] = mean_or_nan(disp_d2a > 5)
    m["A2D_disp_p50"] = pct(disp_a2d, (50,))[0]
    m["A2D_disp_gt5m_share"] = mean_or_nan(disp_a2d > 5)
    near = np.zeros(N, bool)
    for t in d2a:
        near[max(0, t - 5):t + 6] = True
    m["teleports_within5f_of_D2A_share"] = mean_or_nan(tele[near]) if near.any() else np.nan
    m["teleports_within5f_of_D2A_count"] = int((tele & near).sum())
    m["teleports_in_D2A_frames_share"] = mean_or_nan(tele[d2a]) if d2a.size else np.nan

    # ------------------------------------------------------------------ F. ball vs players
    xy = g.xy.astype(np.float64)
    dist = np.hypot(xy[..., 0] - b[:, None, 0], xy[..., 1] - b[:, None, 1])
    dmin = np.where(np.isfinite(dist), dist, np.inf).min(axis=1)
    dmin[~np.isfinite(dmin)] = np.nan
    m["dmin_alive_p50"], m["dmin_alive_p90"] = pct(dmin[alive], (50, 90))[:2]
    m["dmin_dead_p50"], m["dmin_dead_p90"] = pct(dmin[dead], (50, 90))[:2]
    m["alive_player_within1m_share"] = mean_or_nan(dmin[alive] <= 1)
    m["alive_player_within2m_share"] = mean_or_nan(dmin[alive] <= 2)
    m["dead_player_within1m_share"] = mean_or_nan(dmin[dead] <= 1)
    m["players_visible_p50"] = float(np.median(np.isfinite(xy[..., 0]).sum(1)))

    # ------------------------------------------------------------------ G. hard cases for a broadcast detector
    hard_z = alive & (z > 2)
    hard_v = alive & (fd3 > 20)
    hard_p = alive & (dmin <= 1)
    m["alive_z_gt2_share"] = mean_or_nan(hard_z[alive])
    m["alive_fd3_gt20_share"] = mean_or_nan(hard_v[alive & np.isfinite(fd3)])
    m["alive_near_player_1m_share"] = mean_or_nan(hard_p[alive])
    m["alive_any_hard_share"] = mean_or_nan((hard_z | hard_v | hard_p)[alive])

    # aggregates of the first frame of every D episode, kept for the table
    del g, xy, dist
    return m


def bar_ath_visibility():
    """Share of finite tr.ball per GT code inside the public window (aggregates only)."""
    from common import LO, HI, gt_codes  # sets sys.path for mtah_2027
    from mtah_2027 import atd
    tr = atd.load()
    codes = gt_codes()
    fin = np.isfinite(tr.balon).all(axis=1)
    print(f"BAR-ATH frames: tr.balon {len(fin)}, GT codes {len(codes)}")
    rows = {}
    for code, name in [(0, "H"), (1, "A"), (2, "D"), (3, "X")]:
        sel = codes[LO:HI] == code
        rows[name] = float(fin[LO:HI][sel].mean()) if sel.any() else np.nan
        rows[name + "_n"] = int(sel.sum())
        # share of frames whose ball is identical to the previous frame (a held / frozen ball)
        same = np.all(tr.balon[1:] == tr.balon[:-1], axis=1) & np.isfinite(tr.balon[1:]).all(axis=1)
        same = np.r_[False, same]
        rows[name + "_frozen"] = float(same[LO:HI][sel].mean()) if sel.any() else np.nan
    rows["window_all"] = float(fin[LO:HI].mean())
    rows["match_all"] = float(fin.mean())
    return rows


def main():
    cols = {}
    for gid in MATCHES:
        print(f"[{gid}] ...", flush=True)
        cols[gid] = analyse(gid)
    df = pd.DataFrame(cols)
    df["min"] = df[MATCHES].min(axis=1)
    df["max"] = df[MATCHES].max(axis=1)
    csv = os.path.join(OUT_DIR, "dfl_ball_metrics.csv")
    df.to_csv(csv)
    with pd.option_context("display.width", 250, "display.max_rows", 500, "display.float_format",
                           lambda v: f"{v:.4g}"):
        print(df.to_string())
    print(f"\nwritten {csv}")

    print("\n=== BAR-ATH (public window = understanding only) ===")
    for k, v in bar_ath_visibility().items():
        print(f"{k:>10}: {v:.4g}" if isinstance(v, float) else f"{k:>10}: {v}")


if __name__ == "__main__":
    main()
