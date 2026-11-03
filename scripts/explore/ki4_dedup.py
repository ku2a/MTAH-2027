"""KI4: deduplicate near-coincident tracking slots of the same team.

Problem (KI0, exp-073): the BAR-ATH tracker sometimes gives two slots to one player, so more than 11
slots of one team are present at once (home 9.2% of play frames, away ~4-5%, up to 24). Duplicates
bias team centroid, spread and counts.

Rule implemented in dedup_slots():
  * Two slots of the same team are a duplicate PAIR on frame f when both are present, their distance
    is < d_max, and the near-coincident stretch is a contiguous run of >= min_overlap_s seconds.
  * Per team and per frame, slots are ranked by total presence on the whole file (longer presence
    first). A slot is kept unless a duplicate-pair partner that ranks earlier is kept on that frame;
    in that case it is DROPPED for that frame (set to NaN). "Keep one, drop the other during the
    overlap" (no averaging). Clusters of 3+ are handled greedily, so the kept slots of a team are
    pairwise further apart than d_max on every frame where they are both present in a qualifying run.
  * Outside the qualifying runs nothing changes. A slot is never dropped without a kept partner
    within d_max, so the count of kept slots never falls below the number of distinct non-overlapping
    players.

Diagnostic: BAR-ATH sensitivity grid (d_max x min_overlap_s), DFL clean false-merge reference (7 matches,
true identities, every drop is a false merge), feature shift on the chosen setting, and the residue.

Aggregate statistics only: nothing per frame or per coordinate is printed (competition rules).

    OMP_NUM_THREADS=2 systemd-run --user --scope -q -p MemoryMax=1500M -p MemorySwapMax=0 \
        uv run python scripts/explore/ki4_dedup.py
"""
import math
import os
import sys
import time
import warnings

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "scripts", "explore"))
sys.path.insert(0, os.path.join(ROOT, "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import dfl_lib  # noqa: E402
from ki0_barath_id_continuity import load_barath, load_dfl, pct, MIN_N  # noqa: E402

FPS = 25
MAX_PLAYERS = 11
D_GRID = (1.0, 1.5, 2.0, 3.0)
OVL_GRID = (0.2, 0.5, 1.0)
FALSE_MERGE_MAX_PCT = 0.1   # DFL false merges, % of player-frames
OUT = os.path.join(ROOT, "out", "explore", "ki4")
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def _long_runs(m, L):
    """Keep only the True frames that belong to a run of at least L consecutive True frames."""
    if L <= 1:
        return m.copy()
    idx = np.arange(len(m))
    fwd = idx - np.maximum.accumulate(np.where(m, -1, idx))     # run length from its start up to f
    mr = m[::-1]
    idr = np.arange(len(mr))
    bwd = (idr - np.maximum.accumulate(np.where(mr, -1, idr)))[::-1]  # run length from f to its end
    return m & (fwd + bwd - 1 >= L)


def _runs(mask):
    d = np.diff(np.r_[0, mask.astype(np.int8), 0])
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def dedup_slots(xy, team, fps=FPS, d_max=1.5, min_overlap_s=0.5):
    """Remove duplicate same-team slots during near-coincident overlaps.

    xy: (N, S, 2) metres, NaN where a slot is absent. team: (S,) 0 / 1.
    Returns (xy_dedup, report). report holds, per team t: "slots" (slot indices), "drop" (N, k) bool,
    "dconf" (N, k) distance to the kept partner on dropped frames (inf elsewhere), and "L" (min overlap
    in frames). Presence is only changed where drop is True.
    """
    xy = np.asarray(xy, dtype=np.float64)
    team = np.asarray(team)
    N = xy.shape[0]
    out = xy.copy()
    L = max(1, int(math.ceil(min_overlap_s * fps - 1e-9)))
    rep = {"L": L, "slots": {}, "drop": {}, "dconf": {}}
    for t in (0, 1):
        sl = np.flatnonzero(team == t)
        k = len(sl)
        P = np.isfinite(xy[:, sl, 0])
        drop = np.zeros((N, k), bool)
        dconf = np.full((N, k), np.inf)
        rep["slots"][t], rep["drop"][t], rep["dconf"][t] = sl, drop, dconf
        if k < 2:
            continue
        # qualifying duplicate pairs: near-coincident contiguous runs of >= L frames
        Q = {}
        for a in range(k):
            for b in range(a + 1, k):
                both = P[:, a] & P[:, b]
                if not both.any():
                    continue
                diff = xy[:, sl[a]] - xy[:, sl[b]]
                d = np.hypot(diff[:, 0], diff[:, 1])
                near = both & (d < d_max)
                if near.sum() < L:
                    continue
                q = _long_runs(near, L)
                if q.any():
                    idx = np.flatnonzero(q)   # sparse: only the frames where the pair qualifies
                    Q[(a, b)] = (idx, d[idx])
        # greedy per frame: longer-present slots first
        order = np.argsort(-P.sum(0), kind="stable")
        keep = np.zeros((N, k), bool)
        ranked = []
        for s in order:
            conflict = np.zeros(N, bool)
            dc = np.full(N, np.inf)
            for t2 in ranked:
                key = (s, t2) if s < t2 else (t2, s)
                if key in Q:
                    idx, dv = Q[key]
                    c = keep[idx, t2]
                    hit = idx[c]
                    conflict[hit] = True
                    dc[hit] = np.minimum(dc[hit], dv[c])
            keep[:, s] = P[:, s] & ~conflict
            drop[:, s] = P[:, s] & conflict
            dconf[:, s] = np.where(drop[:, s], dc, np.inf)
            ranked.append(s)
        for j in range(k):
            out[drop[:, j], sl[j], :] = np.nan
    return out, rep


def segment_stats(rep, play=None):
    """Pooled dropped segments: durations (s), median distance to the kept partner per segment (m)."""
    durs, dists, n_seg, n_slot_frames = [], [], 0, 0
    for t, drop in rep["drop"].items():
        dc = rep["dconf"][t]
        for j in range(drop.shape[1]):
            col = drop[:, j]
            if play is not None:
                col = col & play
            st, en = _runs(col)
            n_seg += len(st)
            n_slot_frames += int(col.sum())
            for a, b in zip(st, en):
                durs.append((b - a) / FPS)
                seg = dc[a:b, j]
                seg = seg[np.isfinite(seg)]
                dists.append(float(np.median(seg)) if seg.size else np.nan)
    return np.asarray(durs), np.asarray(dists), n_seg, n_slot_frames


def team_counts(xy, team, play):
    """Per team: present slots per frame (N,) restricted to nothing; and total present on play frames."""
    res = {}
    for t in (0, 1):
        sl = np.flatnonzero(team == t)
        res[t] = np.isfinite(xy[:, sl, 0]).sum(1)
    return res


def team_features(xy, team):
    """Per team and frame: centroid x, y and spread (RMS of x/y std over present players), NaN if < 2."""
    res = {}
    for t in (0, 1):
        sl = np.flatnonzero(team == t)
        X = xy[:, sl, 0]
        Y = xy[:, sl, 1]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            n = np.isfinite(X).sum(1)
            cx, cy = np.nanmean(X, 1), np.nanmean(Y, 1)
            spread = np.sqrt(np.nanvar(X, 1) + np.nanvar(Y, 1))
        bad = n < 2
        cx[bad] = cy[bad] = spread[bad] = np.nan
        res[t] = (cx, cy, spread)
    return res


def closest_pair(xy, team, sel):
    """Per selected frame and team: distance of the closest same-team pair of present slots."""
    res = {}
    for t in (0, 1):
        sl = np.flatnonzero(team == t)
        X = xy[sel][:, sl, :]
        P = np.isfinite(X[..., 0])
        dmin = np.full(len(sel), np.inf)
        for a in range(len(sl)):
            for b in range(a + 1, len(sl)):
                both = P[:, a] & P[:, b]
                d = np.hypot(*(X[:, a] - X[:, b]).T)
                dmin = np.where(both, np.minimum(dmin, d), dmin)
        res[t] = dmin
    return res


def main():
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    os.makedirs(OUT, exist_ok=True)
    rows = []

    def add(section, cfg, group, metric, value, n=np.nan):
        rows.append(dict(section=section, d_max=cfg[0], min_overlap_s=cfg[1], group=group, metric=metric,
                         value=value, n=n))

    # ---------------------------------------------------------------- BAR-ATH (GK-cleaned, submission path)
    tr, tr_c, pid, periods = load_barath()
    team = tr.equipo.astype(np.int8)
    gk_xy = tr_c.metros(tr_c.xy)
    del tr, tr_c
    play = pid >= 0
    n_play = int(play.sum())
    log(f"BAR-ATH loaded: {gk_xy.shape[0]} frames, {gk_xy.shape[1]} slots, {n_play} play frames")
    before = team_counts(gk_xy, team, play)
    base_cfg = ("raw", "raw")
    for t, lab in ((0, "home"), (1, "away")):
        c = before[t][play]
        add(0, base_cfg, lab, "pct_frames_gt11_before", 100 * np.mean(c > MAX_PLAYERS), len(c))
    vis_before = (before[0] + before[1])[play]
    add(0, base_cfg, "all", "visible_mean_before", float(vis_before.mean()), len(vis_before))

    # ---------------------------------------------------------------- DFL clean (false-merge reference)
    dfl = []
    for i, gid in enumerate(dfl_lib.MATCHES):
        xy, team_d, pid_d = load_dfl(gid, i, degraded=False)
        dfl.append((xy, np.asarray(team_d), pid_d >= 0))
        log(f"DFL {gid} loaded ({i + 1}/{len(dfl_lib.MATCHES)})")

    grid = []
    for d_max in D_GRID:
        for ovl in OVL_GRID:
            cfg = (d_max, ovl)
            # BAR-ATH
            out, rep = dedup_slots(gk_xy, team, FPS, d_max, ovl)
            after = team_counts(out, team, play)
            r = {"d_max": d_max, "min_overlap_s": ovl}
            for t, lab in ((0, "home"), (1, "away")):
                c = after[t][play]
                pg = 100 * np.mean(c > MAX_PLAYERS)
                add(1, cfg, lab, "pct_frames_gt11_after", pg, len(c))
                r[f"rem_{lab}"] = pg
                n_team_seg = sum(len(_runs(rep["drop"][t][:, j] & play)[0])
                                 for j in range(rep["drop"][t].shape[1]))
                add(1, cfg, lab, "merges_segments", int(n_team_seg))
            durs, dists, n_seg, n_sf = segment_stats(rep, play)
            add(1, cfg, "all", "dropped_segments", n_seg)
            add(1, cfg, "all", "dropped_slot_frames_pct_of_present",
                100 * n_sf / max(1, sum(np.isfinite(gk_xy[play][:, np.flatnonzero(team == t), 0]).sum()
                                        for t in (0, 1))))
            for q, v in pct(durs).items():
                add(1, cfg, "all", f"merged_overlap_s_p{q}", v, len(durs))
            for q, v in pct(dists).items():
                add(1, cfg, "all", f"pair_dist_m_p{q}", v, len(dists))
            vis_after = (after[0] + after[1])[play]
            add(1, cfg, "all", "visible_mean_after", float(vis_after.mean()), len(vis_after))
            r["merges"] = n_seg

            # DFL clean: every drop is a false merge (true distinct players)
            f_sf = f_pf = f_seg = 0
            f_durs, f_dists = [], []
            for xy_d, team_d, play_d in dfl:
                out_d, rep_d = dedup_slots(xy_d, team_d, FPS, d_max, ovl)
                dd, di, ns, nsf = segment_stats(rep_d, play_d)
                pres = int(sum(np.isfinite(xy_d[play_d][:, np.flatnonzero(team_d == t), 0]).sum()
                               for t in (0, 1)))
                f_sf += nsf
                f_pf += pres
                f_seg += ns
                f_durs.append(dd)
                f_dists.append(di)
            fpct = 100 * f_sf / max(1, f_pf)
            add(2, cfg, "dfl_clean", "false_merge_pct_player_frames", fpct, f_pf)
            add(2, cfg, "dfl_clean", "false_merge_segments", f_seg)
            fd = np.concatenate(f_durs)
            fdi = np.concatenate(f_dists)
            for q, v in pct(fd).items():
                add(2, cfg, "dfl_clean", f"merged_overlap_s_p{q}", v, len(fd))
            for q, v in pct(fdi).items():
                add(2, cfg, "dfl_clean", f"pair_dist_m_p{q}", v, len(fdi))
            r["dfl_false_pct"] = fpct
            r["dfl_segments"] = f_seg
            grid.append(r)
            log(f"grid d_max={d_max} ovl={ovl}: home>11 {r['rem_home']:.2f}% away>11 {r['rem_away']:.2f}% "
                f"merges {n_seg} DFL false {fpct:.4f}%")
            del out, rep, out_d, rep_d

    gdf = pd.DataFrame(grid)
    print("\n== sensitivity grid (BAR-ATH frames >11 after dedup, merges; DFL clean false merges) ==")
    print(gdf.round(4).to_string(index=False))

    # ---------------------------------------------------------------- choose the default
    ok = gdf[gdf.dfl_false_pct <= FALSE_MERGE_MAX_PCT].copy()
    if len(ok):
        ok["rem_total"] = ok.rem_home + ok.rem_away
        best = ok.sort_values(["rem_total", "dfl_false_pct"]).iloc[0]
    else:
        best = gdf.sort_values("dfl_false_pct").iloc[0]
    d_sel, o_sel = float(best.d_max), float(best.min_overlap_s)
    cfg = (d_sel, o_sel)
    print(f"\nchosen default: d_max={d_sel} m, min_overlap_s={o_sel} "
          f"(DFL false {best.dfl_false_pct:.4f}% <= {FALSE_MERGE_MAX_PCT}%: {len(ok) > 0})")
    add(3, cfg, "choice", "chosen", 1.0)

    # ---------------------------------------------------------------- feature shift on the chosen setting
    out, rep = dedup_slots(gk_xy, team, FPS, d_sel, o_sel)
    fb = team_features(gk_xy, team)
    fa = team_features(out, team)
    shifts = {"all": {"dcx": [], "dcy": [], "dsp": [], "disp": []}}
    for t, lab in ((0, "home"), (1, "away")):
        changed = rep["drop"][t].any(1) & play
        shifts[lab] = {"dcx": [], "dcy": [], "dsp": [], "disp": []}
        dx = fa[t][0] - fb[t][0]
        dy = fa[t][1] - fb[t][1]
        dsp = fa[t][2] - fb[t][2]
        ok_f = changed & np.isfinite(dx) & np.isfinite(dy) & np.isfinite(dsp)
        for key, val in (("dcx", dx), ("dcy", dy), ("dsp", dsp), ("disp", np.hypot(dx, dy))):
            shifts[lab][key] = val[ok_f]
            shifts["all"][key].append(val[ok_f])
        add(3, cfg, lab, "frames_changed", int(changed.sum()), n_play)
    for key in ("dcx", "dcy", "dsp", "disp"):
        shifts["all"][key] = np.concatenate(shifts["all"][key])
    for lab in ("all", "home", "away"):
        for key, name in (("dcx", "centroid_x_delta_m"), ("dcy", "centroid_y_delta_m"),
                          ("dsp", "spread_delta_m"), ("disp", "centroid_shift_m")):
            for q, v in pct(shifts[lab][key], (5, 50, 95)).items():
                add(3, cfg, lab, f"{name}_p{q}", v, len(shifts[lab][key]))

    # ---------------------------------------------------------------- what remains
    for t, lab in ((0, "home"), (1, "away")):
        after = team_counts(out, team, play)[t]
        sel = np.flatnonzero(play & (after > MAX_PLAYERS))
        n_sel = len(sel)
        add(4, cfg, lab, "frames_gt11_remaining_n", n_sel, n_play)
        add(4, cfg, lab, "frames_gt11_remaining_pct_play", 100 * n_sel / max(1, n_play), n_play)
        if n_sel:
            dmin = closest_pair(out, team, sel)[t]
            dmin = dmin[np.isfinite(dmin)]
            for q, v in pct(dmin).items():
                add(4, cfg, lab, f"closest_same_team_pair_m_p{q}", v, len(dmin))
            add(4, cfg, lab, "pct_closest_pair_gt_d_max",
                100 * np.mean(dmin > d_sel) if len(dmin) >= MIN_N else np.nan, len(dmin))
            add(4, cfg, lab, "pct_closest_pair_gt_3m",
                100 * np.mean(dmin > 3.0) if len(dmin) >= MIN_N else np.nan, len(dmin))
            print(f"remaining {lab}: {n_sel} frames, closest pair p5/p50/p95 = "
                  + " / ".join(f"{np.percentile(dmin, q):.2f}" if len(dmin) >= MIN_N else "n<20"
                               for q in (5, 50, 95)))

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "summary.csv"), index=False)
    log(f"wrote {os.path.join(OUT, 'summary.csv')}")


if __name__ == "__main__":
    main()
