"""Restart team model (D-T9, exp-025): who takes the set piece, from player positions only.
Trained on the restarts logged in the 3 public Metrica matches (SET PIECE / goal kick events with
their team; human labels of OTHER matches). Applied to our match at the end of each decoded stoppage.
Coordinates are turned so that team 0 defends x = 0; augmentation swaps the teams (mirror the
pitch, flip the label) and drops players like our tactical camera (deadlib.truncate_like).
"""
import numpy as np

from deadlib import truncate_like

FPS = 25
OFFSETS = (0, 12, 25, 37, 50)        # frames before the restart frame used as training samples
BOX_DEPTH, BOX_HALF_W, EDGE = 16.5, 20.16, 2.5


def defends_left(xy, team, mask):
    """True if team 0 defends x = 0 over the frames in `mask` (its goalkeeper = most extreme slot)."""
    mx = np.nanmean(xy[mask, :, 0], 0)
    cov = np.isfinite(xy[mask, :, 0]).mean(0)
    L = np.nanmax(xy[mask, :, 0])
    ext = np.where(cov > 0.5, np.abs(mx - L / 2), -1)
    gk0 = np.argmax(np.where(team == 0, ext, -1))
    return bool(mx[gk0] < L / 2)


def _team_feats(P, V, team, k, L, W):
    m = (team == k) & np.isfinite(P[:, 0])
    o = (team != k) & np.isfinite(P[:, 0])
    x = P[m, 0] if k == 0 else L - P[m, 0]          # depth from own goal line
    y = P[m, 1]
    f = dict(n=m.sum())
    if m.sum() == 0:
        return f
    xs = np.sort(x)
    f.update(depth_mean=x.mean(), depth_min=xs[0], depth_2nd=xs[1] if len(xs) > 1 else np.nan,
             depth_max=xs[-1], depth_std=x.std(), y_std=y.std(),
             own_box=np.sum((x < BOX_DEPTH) & (np.abs(y - W / 2) < BOX_HALF_W)),
             opp_box=np.sum((x > L - BOX_DEPTH) & (np.abs(y - W / 2) < BOX_HALF_W)),
             touchline=np.sum((y < EDGE) | (y > W - EDGE)),
             goalline=np.sum((x < EDGE) | (x > L - EDGE)),
             centre=np.min(np.hypot(P[m, 0] - L / 2, P[m, 1] - W / 2)),
             speed=np.nanmean(np.hypot(*V[m].T)) if np.isfinite(V[m]).any() else np.nan)
    # the set-piece taker: a player at a boundary with space around him
    edge = m & ((P[:, 1] < 3) | (P[:, 1] > W - 3) | (P[:, 0] < 3) | (P[:, 0] > L - 3))
    if edge.any() and o.any():
        d = np.hypot(*(P[edge][:, None] - P[o][None]).transpose(2, 0, 1)).min(1)
        f["edge_space"] = d.max()
    else:
        f["edge_space"] = 0.0
    return f


def features_at(xy, team, f, L, W, left0):
    """Feature vector at frame f (positions = median of the last second; team 0 defends x = 0)."""
    P = np.nanmedian(xy[max(f - FPS, 0):f + 1], 0)
    V = (np.nanmedian(xy[max(f - 6, 0):f + 1], 0) - np.nanmedian(xy[max(f - FPS - 6, 0):max(f - FPS, 0) + 1], 0))
    if not left0:
        P = np.stack([L - P[:, 0], W - P[:, 1]], 1)
        V = -V
    a, b = _team_feats(P, V, team, 0, L, W), _team_feats(P, V, team, 1, L, W)
    keys = ["n", "depth_mean", "depth_min", "depth_2nd", "depth_max", "depth_std", "y_std", "own_box", "opp_box",
            "touchline", "goalline", "centre", "speed", "edge_space"]
    va = np.array([a.get(k, np.nan) for k in keys], np.float32)
    vb = np.array([b.get(k, np.nan) for k in keys], np.float32)
    return np.concatenate([va, vb, va - vb])


def metrica_restarts(g):
    """(frame, team) of every restart event with a team (set pieces and goal kicks)."""
    from metrica_lib import _is_restart
    ev = g.events[g.events.team.notna()]
    out = []
    for r in ev.itertuples():
        if _is_restart(r.type, r.subtype) and g.period[int(r.start)] > 0:
            out.append((int(r.start), int(r.team), int(r.period)))
    return sorted(set(out))


def training_set(g, counts, rng):
    from metrica_lib import PITCH
    L, W = float(PITCH[0]), float(PITCH[1])
    X, y, grp = [], [], []
    left = {p: defends_left(g.xy, g.team, g.period == p) for p in (1, 2)}
    rs = metrica_restarts(g)
    for xy in (g.xy, truncate_like(g.xy, counts, rng=rng)):
        for f, t, p in rs:
            for off in OFFSETS:
                X.append(features_at(xy, g.team, f - off, L, W, left[p]))
                y.append(t)
                # swapped teams: mirror the pitch, flip the label
                X.append(features_at(xy, 1 - g.team, f - off, L, W, not left[p]))
                y.append(1 - t)
                grp.append(f)
                grp.append(f)
    return np.array(X), np.array(y), np.array(grp)


def restart_model(counts, games=(1, 2, 3), seed=0):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from metrica_lib import load_game
    X, y = [], []
    for gid in games:
        Xg, yg, _ = training_set(load_game(gid), counts, np.random.default_rng(gid))
        X.append(Xg)
        y.append(yg)
    return HistGradientBoostingClassifier(max_iter=200, max_depth=4, random_state=seed).fit(np.concatenate(X), np.concatenate(y))
