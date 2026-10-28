"""RV16 (exp-043): teacher (pseudo-label) quality measured WITHOUT the decoder, on the 3 Metrica matches,
against the GTs of RV3 (exp-042: event GT and the two flight variants `mid` / `cross`).

Teachers (from the Metrica ball + players only, never from events):
  base / ctrl / release / mid   featlib.timed_team_labels (exp-003 / exp-027): control = nearest player
                                < 1.5 m for >= 12 frames; switch 11 frames into the new control run (base),
                                at its start (ctrl), after the old team's last close frame (release) or
                                halfway (mid).
  L2-base / L2-ctrl / L2-mid    literature parameters (ideas/from-literature.md L2, Vidal-Codina): ball
                                smoothed with Savitzky-Golay (7 frames, order 2), control zone 1 m, duel
                                zone 1 m with duel priority (both teams within 1 m = contested: no control,
                                the last team keeps it); same 12-frame run and switch timings as above.
Metrics: coverage and frame accuracy on live, ball-visible frames; accuracy on the exp-010 loose-ball
frames between two different-team controllers and the old-team share there (where inside the flight the
teacher switches); lag of each GT H<->A change to the nearest teacher change to the same team (+-10 s).
    OMP_NUM_THREADS=4 uv run python scripts/explore/rv16_teacher_quality.py
"""
import os

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

import featlib
from common import pm
from exp026_v5 import FPS, GIDS, team_lags
from metrica_lib import load_game
from rv03_metrica_official_gt import OUT, XOUT, loose_change_frames, official_style_gts, team_dist

MODES = ("base", "ctrl", "release", "mid")
L2_ZONE = 1.0


def smooth_ball(ball, window=7, order=2):
    out = ball.copy()
    s, e = featlib.run_bounds(np.isfinite(ball[:, 0]))
    for a, b in zip(s, e + 1):
        if b - a >= window:
            out[a:b] = savgol_filter(ball[a:b], window, order, axis=0)
    return out


def l2_inputs(g):
    """(dmin, near_team) surrogates so that featlib.timed_team_labels sees L2 control frames as 'close'."""
    d = team_dist(g, smooth_ball(g.ball))
    near = d.argmin(1)
    ctrl = (d.min(1) < L2_ZONE) & (d.max(1) >= L2_ZONE)  # one team in the zone, no duel
    return np.where(ctrl, 0.0, np.inf).astype(np.float32), np.where(ctrl, near, -1).astype(np.int8)


def main():
    rows, lag_rows = [], []
    for gid in GIDS:
        g = load_game(gid)
        z = np.load(os.path.join(XOUT, f"exp026_game{gid}.npz"))
        periods = [tuple(map(int, p)) for p in z["periods"]]
        n = len(g.period)
        play = np.zeros(n, bool)
        for a, b in periods:
            play[a:b] = True
        gts, _ = official_style_gts(g)
        for k in gts:
            gts[k][~play] = 3
        native = np.isfinite(g.ball[:, 0])
        lx, last = loose_change_frames(z["dmin"], z["near_team"], native, periods, n)
        lx &= gts["event"] < 2
        runs = pm.valid_runs(gts["event"])
        l2d, l2t = l2_inputs(g)
        teachers = {m: featlib.timed_team_labels(z["dmin"], z["near_team"], native, periods, m) for m in MODES}
        teachers.update({f"L2-{m}": featlib.timed_team_labels(l2d, l2t, native, periods, m) for m in ("base", "ctrl", "mid")})
        for name, team in teachers.items():
            codes = np.where(team >= 0, team, 3).astype(np.int8)
            codes[~play] = 3
            lab = team >= 0
            for gk, gt in gts.items():
                live = play & native & (gt < 2)
                m = live & lab
                ll = np.array([l for l, _ in team_lags(gt, codes, native, runs)])
                f = ll[np.isfinite(ll)]
                rows.append(dict(game=gid, teacher=name, gt=gk, coverage=m.sum() / live.sum(),
                                 acc=np.mean(team[m] == gt[m]), acc_loose=np.mean(team[lx & lab] == gt[lx & lab]),
                                 old_share_loose=np.mean(team[lx & lab] == last[lx & lab]),
                                 n_changes=len(ll), found=len(f) / max(len(ll), 1),
                                 lag_median=np.median(f), lag_abs_le_05=np.mean(np.abs(f) <= 0.5) * len(f) / max(len(ll), 1)))
                lag_rows += [dict(game=gid, teacher=name, gt=gk, lag=l) for l in ll]
        print(f"game {gid}: done ({len(teachers)} teachers)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "rv16_teachers.csv"), index=False)
    pd.DataFrame(lag_rows).to_csv(os.path.join(OUT, "rv16_lags.csv"), index=False)
    pd.set_option("display.width", 200)
    for gk in ("event", "mid", "cross"):
        sub = df[df["gt"] == gk]
        print(f"\n######## GT = {gk} ########")
        print("frame accuracy (live, ball visible, labelled) per match:")
        acc = sub.pivot_table(index="teacher", columns="game", values="acc")
        acc["mean"] = acc.mean(1)
        acc["wins_vs_base"] = [int(((acc.loc[t, list(GIDS)] - acc.loc["base", list(GIDS)]) > 1e-9).sum()) for t in acc.index]
        print(acc.round(3).to_string())
        print("pooled over matches (mean of the 3):")
        print(sub.groupby("teacher")[["coverage", "acc", "acc_loose", "old_share_loose", "found", "lag_median",
                                      "lag_abs_le_05"]].mean().round(3).to_string())
    lg = pd.DataFrame(lag_rows)
    print("\npooled median lag (teacher change - GT change, s; changes with a match in +-10 s):")
    print(lg.dropna().groupby(["teacher", "gt"]).lag.median().unstack().round(2).to_string())


if __name__ == "__main__":
    main()
