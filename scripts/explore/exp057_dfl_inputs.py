"""exp-057 step 1: pipeline inputs for the 7 DFL/IDSSE matches (public data; rows may be printed).

Per match (run one match per process to bound memory):
  1. ball cleaning (label-free): frozen runs (frame-to-frame displacement < 0.02 m for >= 13 frames)
     are set to NaN, together with the anchor frame just before them.
  2. Savitzky-Golay (9, 2) smoothing of the player positions, per slot over finite runs.
  3. team features exactly as exp026 (Metrica): players are packed into 14 columns per team with
     identity reuse (a column keeps its player while on the pitch, so velocities stay per player), then
     exp026's free_families and ball_families. The packing loses no on-pitch player (checked).
  4. P_free (base), P_ball (base) and P_ball (mid) with exp026_v5.oof, the pseudo-labels of exp026
     (pseudo_labels) and exp027 (featlib.timed_team_labels, mode "mid"), same SEEDS.
  5. P(dead): the two dead models (real_w32, real_w8, make_ctx settings of exp055) trained ONCE on the
     3 Metrica games from out/explore/exp055/base_signals_cache.npz (same rows as exp055), then applied
     to the base signals of each match computed from the cleaned, smoothed players.
  6. provider labels as codes (0 = H, 1 = A, 2 = D, 3 = X alive without possession), periods, cleaned
     ball, ball_out (ms.OUT_MARGIN and the DFL pitch size).

Outputs in out/explore/exp057/: feat_{gid}.npz, probs_{gid}.npz, pdead_{gid}.npz, ref_{gid}.npz and
dead_models.pkl. Only aggregates are printed.

    OMP_NUM_THREADS=4 uv run python scripts/explore/exp057_dfl_inputs.py J03WMX
"""
import gc
import os
import pickle
import resource
import sys
import time
import types

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "scripts", "explore"))
sys.path.insert(0, os.path.join(ROOT, "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.signal import savgol_filter  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

import dfl_lib  # noqa: E402
import featlib  # noqa: E402
import make_submission as ms  # noqa: E402
from deadlib import base_signals  # noqa: E402
from exp026_metrica_features import (as_tracking, ball_families, free_families, periods_of,  # noqa: E402
                                     point_globals_at)
from exp026_v5 import SEEDS, oof, pseudo_labels  # noqa: E402
from metrica_lib import PITCH, load_game as load_metrica  # noqa: E402

FPS = 25
OUT = os.path.join(ROOT, "out", "explore", "exp057")
EXP055_CACHE = os.path.join(ROOT, "out", "explore", "exp055", "base_signals_cache.npz")
EXP026_G1 = os.path.join(ROOT, "out", "explore", "exp026_game1.npz")
FROZEN_DISP = 0.02  # m, frame-to-frame displacement that counts as frozen
FROZEN_MIN = 13     # frames
SG_WIN, SG_ORDER = 9, 2
CAP = 14            # columns per team, as exp026 / fe_geometry
DEAD_MODELS = (("real_w32", (1, 2, 4, 8, 16, 32), 32), ("real_w8", (1, 2, 4, 8), 8))
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def make_ctx(arr, cols, wins, max_fut=32):
    """Copied verbatim from exp055_dead_and_lag_fixes.make_ctx (rolling past / centred / future context)."""
    df = pd.DataFrame(arr, columns=cols)
    out = {}
    for c in cols:
        s = df[c]
        for w_s in wins:
            w = w_s * FPS
            past = s.rolling(w, min_periods=1).mean()
            out[f"{c}_p{w_s}"] = past.values
            if w_s <= max_fut:
                fut = s[::-1].rolling(w, min_periods=1).mean()[::-1]
                out[f"{c}_c{w_s}"] = s.rolling(w, center=True, min_periods=1).mean().values
                out[f"{c}_f{w_s}"] = fut.values
                if w_s in (2, 8):
                    out[f"{c}_d{w_s}"] = (fut - past).values
    return pd.DataFrame(out).astype(np.float32).values


# ----------------------------------------------------------------------------- dead-ball models
def dead_models():
    """Trained once (cached in dead_models.pkl) on the 3 Metrica games, exp-055 rows and settings."""
    path = os.path.join(OUT, "dead_models.pkl")
    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    z = np.load(EXP055_CACHE)
    zz = {k: z[k] for k in z.files}
    cols = [str(c) for c in zz["cols"]]
    g1 = load_metrica(1)
    cl = base_signals(g1.xy, g1.team, PITCH)
    log(f"check: exp055 'clean' cache equals base_signals(Metrica 1) and columns match: "
        f"{np.allclose(cl.values.astype(np.float32), zz['g1_clean'], atol=1e-4, equal_nan=True)} / "
        f"{list(cl.columns) == cols}")
    del g1, cl
    models = {"cols": cols}
    for dname, wins, mfut in DEAD_MODELS:
        X, y = [], []
        for gid in (1, 2, 3):
            pl, dd = zz[f"g{gid}_play"], zz[f"g{gid}_dead"]
            Fc = make_ctx(zz[f"g{gid}_clean"], cols, wins, mfut)
            Ft = make_ctx(zz[f"g{gid}_tr_real"], cols, wins, mfut)
            X += [Fc[pl][::5], Ft[pl][::5]]
            y += [dd[pl][::5], dd[pl][::5]]
        clf = HistGradientBoostingClassifier(max_iter=300, random_state=0).fit(np.concatenate(X), np.concatenate(y))
        models[dname] = (clf, wins, mfut)
        log(f"trained {dname}: {sum(len(v) for v in y)} rows, {np.concatenate(X).shape[1]} features")
        del X, y
    os.makedirs(OUT, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(models, f)
    return models


# ----------------------------------------------------------------------------- inputs
def clean_ball(ball):
    """Frozen-ball runs -> NaN (label-free). Returns (cleaned ball, frozen mask)."""
    b = ball.astype(np.float64)
    step = np.hypot(*(b[1:] - b[:-1]).T)
    still = np.r_[False, step < FROZEN_DISP]     # still[i]: frame i within 2 cm of frame i-1
    frozen = np.zeros(len(b), bool)
    s, e = featlib.run_bounds(still)
    for a, z in zip(s, e):
        if z - a + 1 >= FROZEN_MIN:
            frozen[max(a - 1, 0):z + 1] = True
    out = ball.copy()
    out[frozen] = np.nan
    return out, frozen


def smooth_players(xy):
    """Savitzky-Golay per slot over finite runs (runs shorter than the window are kept as they are)."""
    out = xy.copy()
    for j in range(xy.shape[1]):
        ok = np.isfinite(xy[:, j]).all(-1)
        s, e = featlib.run_bounds(ok)
        for a, z in zip(s, e):
            if z - a + 1 >= SG_WIN:
                out[a:z + 1, j] = savgol_filter(xy[a:z + 1, j], SG_WIN, SG_ORDER, axis=0)
    return out


def compact_team(xy_t):
    """(N, S_t, 2) -> (N, CAP, 2). A column keeps its player while the player is on the pitch; a player
    entering takes a column that was empty in the previous frame (so runs break), otherwise a column
    freed in this frame (counted as a fallback: one-frame velocity jump possible)."""
    n = xy_t.shape[0]
    on = np.isfinite(xy_t[..., 0])
    if on.sum(1).max() > CAP:
        raise ValueError(f"more than {CAP} players of one team on the pitch")
    out = np.full((n, CAP, 2), np.nan, np.float32)
    occ = np.full(CAP, -1)
    fallback = 0
    for t in range(n):
        cur = on[t]
        new = np.full(CAP, -1)
        for c in range(CAP):
            p = occ[c]
            if p >= 0 and cur[p]:
                new[c] = p
        held = set(new[new >= 0].tolist())
        free = [c for c in range(CAP) if occ[c] < 0 and new[c] < 0]
        spare = [c for c in range(CAP) if new[c] < 0 and occ[c] >= 0]
        for p in np.flatnonzero(cur):
            if p in held:
                continue
            if free:
                c = free.pop(0)
            else:
                c = spare.pop(0)
                fallback += 1
            new[c] = p
        occ = new
        m = occ >= 0
        out[t, m] = xy_t[t, occ[m]]
    return out, fallback


def pack_teams(xy, team):
    parts, fb, maxon = [], 0, []
    for k in (0, 1):
        sl = np.flatnonzero(team == k)
        maxon.append(int(np.isfinite(xy[:, sl, 0]).sum(1).max()))
        p, f = compact_team(xy[:, sl])
        parts.append(p)
        fb += f
    xy14 = np.concatenate(parts, 1)
    team14 = np.repeat(np.array([0, 1], np.int8), CAP)
    return xy14, team14, fb, maxon


def check_names(names, ref_key):
    ref = np.load(EXP026_G1)
    return len(names) == len(ref[ref_key]) and list(names) == [str(x) for x in ref[ref_key]], len(ref[ref_key])


def auc(y, p):
    ok = np.isfinite(p)
    return roc_auc_score(y[ok], p[ok]), int((~ok).sum())


# ----------------------------------------------------------------------------- one match
def process(gid, models):
    t0 = time.time()
    g = dfl_lib.load_game(gid)
    n = len(g.period)
    pitch = tuple(float(v) for v in g.info["pitch"])
    L, W = pitch
    periods = periods_of(g)
    play = np.isin(g.period, (1, 2))
    st = g.status
    title = g.info.get("title", "")
    log(f"=== {gid} {title}: {n} frames, periods {periods}, pitch {pitch}, slots {g.xy.shape[1]}, "
        f"teams {int(np.sum(g.team == 0))}/{int(np.sum(g.team == 1))} slots")

    # 1. ball
    ball, frozen = clean_ball(g.ball)
    native = np.isfinite(ball[:, 0])
    log(f"ball: frozen {frozen.mean():.1%} of frames; provider dead frames covered {frozen[st == 0].mean():.1%}; "
        f"frozen frames alive {(frozen & (st == 1)).sum() / max(frozen.sum(), 1):.1%}; "
        f"native after cleaning {native.mean():.1%} (before {np.isfinite(g.ball[:, 0]).mean():.1%})")

    # 2-3. players: smooth, pack, features
    xy_s = smooth_players(g.xy)
    xy14, team14, fb, maxon = pack_teams(xy_s, g.team)
    lost = int(np.isfinite(g.xy[..., 0]).sum() - np.isfinite(xy14[..., 0]).sum())
    log(f"players: max on pitch per team {maxon[0]}/{maxon[1]}; on-pitch player-frames lost by packing {lost}; "
        f"column fallbacks {fb}")
    tr = as_tracking(types.SimpleNamespace(xy=xy14, team=team14, ball=ball, period=g.period))
    point_globals_at(tr, periods)
    Xf, nf = free_families(tr)
    Xb, nb = ball_families()
    ok_f, ref_f = check_names(nf, "names_free")
    ok_b, ref_b = check_names(nb, "names_ball")
    log(f"features: free {Xf.shape[1]} (Metrica {ref_f}, names equal {ok_f}); "
        f"ball {Xb.shape[1]} (Metrica {ref_b}, names equal {ok_b})")
    d = tr.distancia_al_balon()
    dmin = np.nanmin(np.where(np.isfinite(d), d, np.inf), 1)
    near = tr.mas_cercano_al_balon()
    near_team = np.where(near >= 0, tr.equipo[np.clip(near, 0, None)], -1).astype(np.int8)
    sign = featlib.attack_sign(tr)
    np.savez_compressed(os.path.join(OUT, f"feat_{gid}.npz"), X_free=Xf, X_ball=Xb, names_free=np.array(nf),
                        names_ball=np.array(nb), dmin=dmin.astype(np.float32), near_team=near_team,
                        periods=np.array(periods), attack_sign=sign)
    del d, near, tr, xy14
    log(f"features saved ({time.time() - t0:.0f}s)")

    # 4. team probabilities (exp026 base, exp027 mid)
    team_b = pseudo_labels(dmin, near_team, native, periods)
    train = play & native & (team_b >= 0)
    y = (team_b == 1).astype(np.int8)
    prior = float(np.mean(y[train]))
    p_free = np.mean([oof(Xf, y, train, play, s) for s in SEEDS], 0).astype(np.float32)
    p_ball = np.mean([oof(Xb, y, train, play, s) for s in SEEDS], 0).astype(np.float32)
    log(f"base models done ({time.time() - t0:.0f}s)")
    team_m = featlib.timed_team_labels(dmin, near_team, native, periods, "mid")
    train_m = play & native & (team_m >= 0)
    y_m = (team_m == 1).astype(np.int8)
    prior_mid = float(np.mean(y_m[train_m]))
    p_ball_mid = np.mean([oof(Xb, y_m, train_m, play, s) for s in SEEDS], 0).astype(np.float32)
    np.savez_compressed(os.path.join(OUT, f"probs_{gid}.npz"), p_free=p_free, p_ball_base=p_ball,
                        p_ball_mid=p_ball_mid, prior=np.float32(prior), prior_mid=np.float32(prior_mid),
                        native=native)
    log(f"mid models done ({time.time() - t0:.0f}s)")

    # 5. P(dead) from the base signals of the cleaned, smoothed players (uncompacted, as in Metrica)
    bs = base_signals(xy_s, g.team, pitch)
    if list(bs.columns) != models["cols"]:
        raise ValueError("base signal columns differ from the exp-055 cache")
    pdead = {}
    for dname, wins, mfut in DEAD_MODELS:
        clf = models[dname][0]
        F = make_ctx(bs.values.astype(np.float32), models["cols"], wins, mfut)
        pdead[dname] = clf.predict_proba(F)[:, 1].astype(np.float32)
        del F
    np.savez_compressed(os.path.join(OUT, f"pdead_{gid}.npz"), p_dead_w32=pdead["real_w32"],
                        p_dead_w8=pdead["real_w8"])
    del bs, xy_s

    # 6. provider labels, ball out
    codes = np.full(n, 3, np.int8)
    codes[(st == 1) & (g.poss == 1)] = 0
    codes[(st == 1) & (g.poss == 2)] = 1
    codes[st != 1] = 2
    with np.errstate(invalid="ignore"):
        ball_out = ((ball[:, 0] < -ms.OUT_MARGIN) | (ball[:, 0] > L + ms.OUT_MARGIN)
                    | (ball[:, 1] < -ms.OUT_MARGIN) | (ball[:, 1] > W + ms.OUT_MARGIN))
    np.savez_compressed(os.path.join(OUT, f"ref_{gid}.npz"), codes=codes, periods=np.array(periods),
                        ball=ball, ball_out=ball_out, native=native, frozen=frozen, status=st, poss=g.poss)

    # sanity (aggregates only)
    alive = play & (st == 1)
    lab = alive & np.isin(codes, (0, 1))
    m = lab & (team_b >= 0)
    log(f"pseudo-labels: coverage on labelled alive frames {m.sum() / lab.sum():.3f}; accuracy vs provider "
        f"{np.mean(team_b[m] == codes[m]):.3f}; prior {prior:.3f}, prior_mid {prior_mid:.3f}")
    mb = lab & native
    log(f"accuracy on alive frames: P_free>0.5 {np.mean((p_free[lab] > 0.5) == (codes[lab] == 1)):.3f}; "
        f"P_ball base>0.5 (ball native) {np.mean((p_ball[mb] > 0.5) == (codes[mb] == 1)):.3f}; "
        f"P_ball mid>0.5 (ball native) {np.mean((p_ball_mid[mb] > 0.5) == (codes[mb] == 1)):.3f}")
    ev = play & (st >= 0)
    dead = (st[ev] == 0).astype(int)
    a8, n8 = auc(dead, pdead["real_w8"][ev])
    a32, n32 = auc(dead, pdead["real_w32"][ev])
    log(f"AUC vs provider dead (status >= 0): p_dead_w8 {a8:.4f} (non-finite {n8}), "
        f"p_dead_w32 {a32:.4f} (non-finite {n32}); provider dead share {dead.mean():.3f}")
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    log(f"done: runtime {time.time() - t0:.0f}s, peak RSS {rss:.0f} MB")


def main(argv):
    os.makedirs(OUT, exist_ok=True)
    gids = argv or dfl_lib.MATCHES
    models = dead_models()
    for gid in gids:
        process(gid, models)
        gc.collect()


if __name__ == "__main__":
    main(sys.argv[1:])
