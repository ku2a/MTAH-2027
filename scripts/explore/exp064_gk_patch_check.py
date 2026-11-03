"""exp-064: check whether gklib.patch_ball_features writes its columns in the layout that
featlib.load_families(BALL) uses (family files in alphabetical order, stored names).

Static part: family order, column counts and names (names are feature names, not data).
Empirical part: aggregates only. Patched rows are compared with the original matrix; a column
whose best-correlated original column is another index signals a shift.
Run from the repo root:  OMP_NUM_THREADS=2 uv run python scripts/explore/exp064_gk_patch_check.py
"""
import copy
import inspect
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts", "explore"))
sys.path.insert(0, os.path.join(ROOT, "src"))

import numpy as np  # noqa: E402
import featlib  # noqa: E402
import gklib  # noqa: E402
from whistle_detect import detect  # noqa: E402
from mtah_2027 import atd  # noqa: E402
from mtah_2027.periods import detect_periods  # noqa: E402

BALL = ["ball_pressure", "ball_structure", "ball_space", "ball_graph", "ball_motion"]

# Names written by each family in patch_ball_features, mirrored from its code (H before A).
PATCH_NAMES = {
    "ball_pressure": ["n3_H", "n5_H", "n10_H", "d1_H", "d2_H", "n3_A", "n5_A", "n10_A", "d1_A", "d2_A",
                      "dmin_H_minus_A", "n5_A_minus_H"],
    "ball_structure": ["bx_minus_defline_H", "bx_minus_centroid_H", "goalside_H",
                       "bx_minus_defline_A", "bx_minus_centroid_A", "goalside_A",
                       "dist_goal_H", "dist_goal_A", "hull_sd_H", "hull_sd_A", "in_hull_H", "in_hull_A",
                       "hull_sd_H_minus_A"],
    "ball_space": ["arrival_team", "pc_A", "cpos_H", "cpos_A", "cpos_A_minus_H"],
    "ball_graph": ["ball_nb_H", "ball_nb_A", "ball_nb_frac_A", "free_lanes_H", "free_lanes_A",
                   "free_lanes_A_minus_H", "free_lanes_frac_H", "free_lanes_frac_A"],
    "ball_motion": ["ball_vx_attack", "ball_speed", "ttc_min_H", "icpt_min_H", "close_max_H",
                    "ttc_min_A", "icpt_min_A", "close_max_A", "icpt_H_minus_A", "ttc_H_minus_A",
                    "leadlag_best_lag_s_H", "leadlag_best_corr_H", "leadlag_corr0_H",
                    "leadlag_best_lag_s_A", "leadlag_best_corr_A", "leadlag_corr0_A"],
}


def static_check():
    print("== static: load_families(BALL) layout vs patch layout ==")
    files = sorted(f for f in os.listdir(featlib.FEAT_DIR) if f.endswith(".npz"))
    print("family files in load order:", [f[:-4] for f in files if f[:-4] in BALL])
    stored_total = 0
    for fam in sorted(BALL):
        z = np.load(os.path.join(featlib.FEAT_DIR, fam + ".npz"))
        stored = [str(n) for n in z["names"]]
        stored_total += len(stored)
        mirror = PATCH_NAMES[fam]
        first = next((i for i, (a, b) in enumerate(zip(stored, mirror)) if a != b), None)
        if first is None and len(stored) == len(mirror):
            status = "names match"
        else:
            status = f"MISMATCH first at pos {first}: stored={stored[first] if first is not None and first < len(stored) else None} patch={mirror[first] if first is not None and first < len(mirror) else None}"
        print(f"{fam:16s} stored={len(stored):3d} patch={len(mirror):3d} X_cols={z['X'].shape[1]:3d} {status}")
    print("total stored columns:", stored_total)
    print("patch concat order (sorted):", sorted(BALL))
    return stored_total


def instrumented_patch(tr_c, X_ball, changed):
    """Run the real patch_ball_features source, but keep the per-family blocks it builds."""
    src = inspect.getsource(gklib.patch_ball_features)
    marker = "    X_new = X_ball_orig.copy()"
    assert src.count(marker) == 1
    src = src.replace(marker, "    _OUT['fams'] = fams\n    _OUT['order'] = order\n" + marker)
    ll_marker = "        cols += [lag_s[idx], cbest[idx], c0[idx]]"
    assert src.count(ll_marker) == 1
    src = src.replace(ll_marker, "        _OUT.setdefault('ll', []).append((lag_s, cbest, c0))\n" + ll_marker)
    ns = dict(gklib.__dict__)
    ns["_OUT"] = {}
    exec(src, ns)
    out = ns["patch_ball_features"](tr_c, X_ball, changed)
    return out, ns["_OUT"]


LEADLAG_COLS = [18, 19, 20, 21, 22, 23]  # ball_motion:leadlag_* (H then A), global positions in the 54-col matrix


def patch_ball_features_fixed(tr_c, X_ball, changed):
    """Candidate fix: the real patch, plus lead-lag columns rewritten on every graded ball-visible row.

    The lead-lag window (4 s) and the centroid velocity it reads reach ~2 s beyond the changed frames,
    but patch_ball_features only rewrites rows within +-3 frames of a change (ch_vel).
    """
    X_new, info = instrumented_patch(tr_c, X_ball, changed)
    play = featlib.play_mask(X_ball.shape[0])
    B0 = featlib.oriented_ball(tr_c)
    rows = np.flatnonzero(play & tr_c.balon_visible & np.isfinite(B0[:, 0]))
    ll = info["ll"]  # [(lag, corr_best, corr0) for H, (lag, corr_best, corr0) for A], full N
    for t, (lag_s, cbest, c0) in enumerate(ll):
        base = 18 + 3 * t
        X_new[rows, base] = lag_s[rows]
        X_new[rows, base + 1] = cbest[rows]
        X_new[rows, base + 2] = c0[rows]
    return X_new


def main():
    static_check()
    ksum = [str(n) for n in np.load(os.path.join(featlib.FEAT_DIR, "ball_kin2.npz"))["names"]]
    print("ball_kin2 (not in BALL) columns:", len(ksum), "| sorts before ball_motion, so loading all families shifts ball_motion indices")

    tr = featlib.load_tracking()
    ev = detect(25)
    whistles = ev[(ev.max_contrast >= 35) & (ev.max_harm >= 20) & (ev.dur_s >= 0.4)].frame.values
    periods = detect_periods(tr.metros(tr.xy), tr.velocidad, tr.equipo, tuple(atd.CAMPO), whistles)
    featlib.PLAY = periods
    featlib.HALVES = periods
    print("periods:", periods)

    X_ball, names = featlib.load_families(BALL)
    tr_c, changed, stats = gklib.clean_goalkeepers(tr, periods)
    print("GK stats:", stats, "| changed frames:", int(changed.sum()))

    X_cln, info = instrumented_patch(tr_c, X_ball, changed)
    fams, order = info["fams"], info["order"]
    print("== patch blocks in order:", order, [fams[k].shape[1] for k in order])

    # frames rewritten by the patch (ball-visible, velocity-window of a changed frame)
    diff_rows = np.flatnonzero(np.any(~np.isclose(X_cln, X_ball, equal_nan=True), 1))
    print(f"rows rewritten: {len(diff_rows)} of {X_ball.shape[0]} "
          f"({len(diff_rows) / featlib.play_mask(X_ball.shape[0]).sum():.2%} of play frames)")
    Xo, Xp = X_ball[diff_rows], X_cln[diff_rows]

    print("\n== empirical: per column, patched vs original (on rewritten rows) ==")
    print(f"{'j':>2} {'name':28s} {'corr_self':>9s} {'mad':>9s} {'best_k':>6s} {'best_name':28s} {'best_r':>7s}")
    shift_rows = []
    for j, nm in enumerate(names):
        a, b = Xp[:, j], Xo[:, j]
        ok = np.isfinite(a) & np.isfinite(b)
        cs = np.corrcoef(a[ok], b[ok])[0, 1] if ok.sum() > 2 and a[ok].std() > 0 and b[ok].std() > 0 else np.nan
        mad = np.mean(np.abs(a[ok] - b[ok])) if ok.any() else np.nan
        best_k, best_r = -1, -np.inf
        for k in range(Xo.shape[1]):
            c = Xo[:, k]
            m = np.isfinite(a) & np.isfinite(c)
            if m.sum() < 3 or a[m].std() == 0 or c[m].std() == 0:
                continue
            r = np.corrcoef(a[m], c[m])[0, 1]
            if r > best_r:
                best_r, best_k = r, k
        if best_k != j:
            shift_rows.append((j, nm, best_k, names[best_k], best_r))
        print(f"{j:2d} {nm[:28]:28s} {cs:9.3f} {mad:9.3f} {best_k:6d} {names[best_k][:28]:28s} {best_r:7.3f}")
    print("\ncolumns whose best original match is another column:", len(shift_rows))
    for j, nm, k, nk, r in shift_rows:
        print(f"  patched {j:2d} {nm} -> best original {k} {nk} (r={r:.3f})")

    # rewritten rows outside the graded halves (were NaN before, now filled?)
    play = featlib.play_mask(X_ball.shape[0])
    print("rewritten rows outside play mask:", int((~play[diff_rows]).sum()))
    j_vx = names.index("ball_motion:ball_vx_attack")
    print("ball_vx: rows where orig NaN and patched finite:",
          int((~np.isfinite(X_ball[:, j_vx]) & np.isfinite(X_cln[:, j_vx])).sum()))

    # leadlag stale check: the 4 s window reads centroid velocities up to ~2 s away, but only
    # ch_vel (+-3 frames) rows are rewritten. Compare full-N lead-lag arrays original vs cleaned.
    _, info0 = instrumented_patch(tr, X_ball, np.zeros(tr.n_frames, bool))
    _, info1 = instrumented_patch(tr_c, X_ball, changed)
    vis_play = play & tr.balon_visible
    notp = vis_play.copy()
    notp[diff_rows] = False
    for t, (a0, a1) in enumerate(zip(info0["ll"], info1["ll"])):
        for nm, u, v in zip(("lag", "corr_best", "corr0"), a0, a1):
            d = np.abs(u[notp] - v[notp])
            n_diff = int(np.nansum(d > 1e-6) + np.sum(np.isnan(u[notp]) != np.isnan(v[notp])))
            print(f"stale check team={'HA'[t]} {nm}: unpatched visible play rows={int(notp.sum())} "
                  f"changed={n_diff} ({n_diff / max(int(notp.sum()), 1):.2%})")

    # is the stored ball_vx itself consistent with the current ball velocity? (all graded visible rows)
    vb = featlib.velocities(featlib.oriented_ball(tr))
    vb[~(np.hypot(vb[:, 0], vb[:, 1]) <= gklib.VMAX_BALL)] = np.nan
    gvis = play & tr.balon_visible & np.isfinite(featlib.oriented_ball(tr)[:, 0])
    rec = vb[:, 0].astype(np.float32)
    stored = X_ball[:, j_vx]
    for lbl, msk in (("rewritten", np.isin(np.arange(len(gvis)), diff_rows) & gvis),
                     ("unrewritten", gvis & ~np.isin(np.arange(len(gvis)), diff_rows))):
        nan_mis = int(np.sum(np.isnan(stored[msk]) != np.isnan(rec[msk])))
        both = msk & np.isfinite(stored) & np.isfinite(rec)
        val_mis = int(np.sum(np.abs(stored[both] - rec[both]) > 1e-4))
        print(f"stored vs recomputed ball_vx [{lbl}]: rows={int(msk.sum())} nan_mismatch={nan_mis} "
              f"value_mismatch={val_mis}")

    mis = np.flatnonzero(np.isnan(stored) != np.isnan(rec))
    mis = mis[np.isin(mis, diff_rows)]
    if len(mis):
        seg_starts = np.flatnonzero(np.diff(mis, prepend=-10) > 1)
        print(f"NaN-mismatch rows: n={len(mis)} segments={len(seg_starts)} "
              f"min_frame={mis.min()} max_frame={mis.max()} "
              f"in_play={int(play[mis].sum())} stored_nan_share={float(np.mean(np.isnan(stored[mis]))):.2f}")
        print("segment lengths (first 15):", np.diff(np.append(seg_starts, len(mis)))[:15].tolist())
        print("tracking: ball visible share in those rows:", float(np.mean(tr.balon_visible[mis])))

    # candidate fix: lead-lag on all graded ball-visible rows
    X_fix = patch_ball_features_fixed(tr_c, X_ball, changed)
    play_vis = play & tr.balon_visible & np.isfinite(featlib.oriented_ball(tr)[:, 0])
    ll_changed = np.flatnonzero(np.any(~np.isclose(X_fix[:, LEADLAG_COLS], X_cln[:, LEADLAG_COLS],
                                                   equal_nan=True), 1))
    print(f"\n== candidate fix ==\nrows whose lead-lag changes vs unfixed patch: {len(ll_changed)} "
          f"({len(ll_changed) / int(play.sum()):.2%} of play frames; "
          f"{len(ll_changed) / max(int((play_vis & ~np.isin(np.arange(len(play)), diff_rows)).sum()), 1):.2%} "
          f"of unpatched visible play rows)")
    rows_all = np.union1d(diff_rows, ll_changed)
    print(f"rows touched by the fix in total: {len(rows_all)} ({len(rows_all) / int(play.sum()):.2%} of play frames)")
    Xo2, Xf2 = X_ball[diff_rows], X_fix[diff_rows]
    shifted = 0
    for j in LEADLAG_COLS + [8, 9, 34]:
        a, b = Xf2[:, j], Xo2[:, j]
        ok = np.isfinite(a) & np.isfinite(b)
        c_self = np.corrcoef(a[ok], b[ok])[0, 1]
        print(f"fixed col {j:2d} {names[j]:32s} corr_self={c_self:.3f} mad={np.mean(np.abs(a[ok] - b[ok])):.3f}")
    # max abs diff and mean of ball_vx_attack, aggregate only
    j_vx = names.index("ball_motion:ball_vx_attack")
    d = np.abs(Xp[:, j_vx] - Xo[:, j_vx])
    print(f"\nball_vx_attack on rewritten rows: changed={np.nansum(d > 1e-6)} "
          f"max_abs_diff={np.nanmax(d):.3f} mean_patched={np.nanmean(Xp[:, j_vx]):.3f} "
          f"mean_orig={np.nanmean(Xo[:, j_vx]):.3f}")


if __name__ == "__main__":
    main()
