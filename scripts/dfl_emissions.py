"""Team emissions trained on the REAL provider labels of the 7 public DFL/IDSSE matches (make_submission v7).

Ported from the exploration scripts exp057_dfl_inputs.py (preprocessing and features) and exp059_dfl_real_labels.py
(training recipe); see docs/notes/ for the experiments. The DFL data are public (other matches), rows may be shown.

Per DFL match (scripts/explore/dfl_lib.py, raw XML in data/external/dfl/, downloaded by scripts/download_dfl.py):
  1. ball: frozen runs (displacement < 2 cm per frame for >= 13 frames) -> NaN, with the anchor frame before them;
  2. players: Savitzky-Golay (9, 2) smoothing of every track over its finite runs;
  3. players packed into 14 columns per team with a stable identity (compact_team), as exp-026 / fe_geometry;
  4. 166 free features (exp-026 free_families: the five fe_geometry families) and 54 ball features
     (exp-026 ball_families: the five fb_ball families) on that tracking;
  5. provider labels: codes 0 = H, 1 = A (alive with possession), 2 = dead, 3 = alive without possession.

Models (exp-059 recipe, exp026_v5.oof settings): training rows = alive frames with code 0/1, every STEP-th frame
of the match; label = away (code 1). P_free_real on the free features of all rows, P_ball_real on the ball
features of the rows with a native (cleaned) ball. For each seed in SEEDS a HistGradientBoostingClassifier
(max_iter 200, random_state = seed) is fitted and the probabilities are averaged over the seeds. The away prior
is the away share of all alive frames of the 7 matches.

Caches under out/cache/dfl/ (gitignored). Keys are sha256 digests of the raw match files, of the source files
that compute the features, and of the training recipe, so a stale cache is never reused. The output with an empty
cache is the same bytes: every step is deterministic (fixed random_state, fixed row order, fixed thread count).

Degraded training (make_submission v7b, exp-068): the same models, but the smoothed DFL player positions are
thinned with deadlib.truncate_like before packing (per 250-frame block keep the k players closest in x to the
block's centroid, k drawn from the BAR-ATH visible-player counts), with rng = default_rng(1000 + index of the
match in GIDS), exactly as scripts/explore/exp068_dfl_degraded.py. The counts come from the BAR-ATH tracking
(barath_counts, official play periods). Degraded and clean features are cached under different keys.

Run through make_submission:  uv run python scripts/make_submission.py --variant v7   (or v7b)
"""
import contextlib
import glob
import hashlib
import os
import pickle
import sys
import time
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts", "explore"))
sys.path.insert(0, os.path.join(ROOT, "src"))

import numpy as np  # noqa: E402
from scipy.signal import savgol_filter  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402

import common  # noqa: E402  (official periods: common.HALVES, featlib.KICKOFF_2H)
import dfl_lib  # noqa: E402
import featlib  # noqa: E402
import fe_geometry as fg  # noqa: E402
from deadlib import truncate_like  # noqa: E402
from exp026_metrica_features import (as_tracking, ball_families, free_families, periods_of,  # noqa: E402
                                     point_globals_at)

CACHE_DIR = os.path.join(ROOT, "out", "cache", "dfl")
GIDS = dfl_lib.MATCHES          # sorted match ids: the row order of the training set
SEEDS = (0, 1, 2)               # exp026_v5.SEEDS, as in exp059
STEP = 5                        # every 5th frame (exp026_v5.STEP)
MAX_ITER = 200                  # exp026_v5.oof / exp059 fit_gbm
FROZEN_DISP = 0.02              # m, frame-to-frame displacement that counts as frozen
FROZEN_MIN = 13                 # frames
SG_WIN, SG_ORDER = 9, 2
CAP = 14                        # columns per team (fe_geometry)
FEATURE_VERSION = "v7-dfl-features-1"
RECIPE_VERSION = "v7-dfl-recipe-1"
DEGRADE_BLOCK = 250             # frames (10 s), deadlib.truncate_like default (exp-068)
DEGRADE_SEED0 = 1000            # rng of match i = default_rng(DEGRADE_SEED0 + i) (exp-068)
OFFICIAL_PLAY = [(common.HALVES[0][0], common.HALVES[0][1]), (featlib.KICKOFF_2H, common.HALVES[1][1])]
# source files whose content changes the cached features or models (their sha256 is part of the keys)
CODE_FILES = (
    os.path.join(ROOT, "scripts", "dfl_emissions.py"),
    os.path.join(ROOT, "scripts", "explore", "dfl_lib.py"),
    os.path.join(ROOT, "scripts", "explore", "deadlib.py"),
    os.path.join(ROOT, "scripts", "explore", "exp026_metrica_features.py"),
    os.path.join(ROOT, "scripts", "explore", "fe_geometry.py"),
    os.path.join(ROOT, "scripts", "explore", "fb_ball.py"),
    os.path.join(ROOT, "scripts", "explore", "gaplib.py"),
    os.path.join(ROOT, "scripts", "explore", "featlib.py"),
    os.path.join(ROOT, "scripts", "explore", "common.py"),
    os.path.join(ROOT, "src", "mtah_2027", "atd.py"),
)
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:7.1f}s] dfl: {msg}", flush=True)


def _sha_file(path, h):
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)


# ----------------------------------------------------------------------------- preprocessing (exp057)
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
    return out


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
    entering takes a column that was empty in the previous frame, otherwise a column freed in this frame."""
    n = xy_t.shape[0]
    on = np.isfinite(xy_t[..., 0])
    if on.sum(1).max() > CAP:
        raise ValueError(f"more than {CAP} players of one team on the pitch")
    out = np.full((n, CAP, 2), np.nan, np.float32)
    occ = np.full(CAP, -1)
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
            c = free.pop(0) if free else spare.pop(0)
            new[c] = p
        occ = new
        m = occ >= 0
        out[t, m] = xy_t[t, occ[m]]
    return out


def pack_teams(xy, team):
    parts = [compact_team(xy[:, np.flatnonzero(team == k)]) for k in (0, 1)]
    xy14 = np.concatenate(parts, 1)
    team14 = np.repeat(np.array([0, 1], np.int8), CAP)
    return xy14, team14


@contextlib.contextmanager
def _dfl_globals(tr, periods):
    """The shared feature code reads featlib / fe_geometry module globals (exp-026 pattern). Point them at the
    DFL match and restore the BAR-ATH state afterwards (featlib._TR must be the BAR-ATH tracking again)."""
    saved = (featlib._TR, featlib.HALVES, featlib.PLAY, featlib.LO, featlib.HI, fg.HALVES)
    try:
        point_globals_at(tr, periods)
        yield
    finally:
        featlib._TR, featlib.HALVES, featlib.PLAY, featlib.LO, featlib.HI, fg.HALVES = saved


def barath_counts():
    """Visible BAR-ATH players per official play frame (the exp026_v5.barath_inputs definition, recomputed here).

    The official periods are rebuilt from common.HALVES: featlib.PLAY is patched with the detected periods by
    make_submission.build() before the emissions are computed."""
    tr = featlib.load_tracking()
    play = np.zeros(tr.n_frames, bool)
    for a, b in OFFICIAL_PLAY:
        play[a:b] = True
    return np.isfinite(tr.xy[..., 0]).sum(1)[play]


def _degrade_tag(counts):
    """Cache tag of the degraded features: block, seed base and a digest of the BAR-ATH counts."""
    h = hashlib.sha256(np.ascontiguousarray(counts, dtype=np.int64).tobytes())
    return f"degraded-b{DEGRADE_BLOCK}-s{DEGRADE_SEED0}-n{len(counts)}-{h.hexdigest()[:16]}"


def _featurize(gid, counts=None):
    """Features and labels of one DFL match (exp057 process(), without the dead-ball part).

    counts=None: clean players. Otherwise the smoothed players are thinned like the BAR-ATH camera
    (exp-068: truncate_like after smoothing, before packing), with the per-match seed of exp-068."""
    g = dfl_lib.load_game(gid)
    n = len(g.period)
    periods = periods_of(g)
    play = np.zeros(n, bool)
    for a, b in periods:
        play[a:b] = True
    ball = clean_ball(g.ball)
    native = np.isfinite(ball[:, 0])
    xy_s = smooth_players(g.xy)
    if counts is not None:
        rng = np.random.default_rng(DEGRADE_SEED0 + GIDS.index(gid))
        xy_s = truncate_like(xy_s, counts, block=DEGRADE_BLOCK, rng=rng)
    xy14, team14 = pack_teams(xy_s, g.team)
    tr = as_tracking(types.SimpleNamespace(xy=xy14, team=team14, ball=ball, period=g.period))
    with _dfl_globals(tr, periods):
        X_free, names_free = free_families(tr)
        X_ball, names_ball = ball_families()
    st = g.status
    codes = np.full(n, 3, np.int8)
    codes[(st == 1) & (g.poss == 1)] = 0
    codes[(st == 1) & (g.poss == 2)] = 1
    codes[st != 1] = 2
    log(f"{gid}: features {X_free.shape[1]} free, {X_ball.shape[1]} ball, {n} frames, {int(play.sum())} play")
    return dict(X_free=X_free.astype(np.float32), X_ball=X_ball.astype(np.float32),
                names_free=np.array(names_free), names_ball=np.array(names_ball),
                codes=codes, native=native, play=play, periods=np.array(periods, np.int64))


# ----------------------------------------------------------------------------- cache keys and files
def _match_key(gid, tag=None):
    """sha256 of the raw files of the match, of the feature code, of the feature version and of the
    degradation tag (None for clean players)."""
    h = hashlib.sha256(FEATURE_VERSION.encode())
    if tag is not None:
        h.update(tag.encode())
    for kind in ("02_01_matchinformation", "03_02_events_raw", "04_03_positions_raw_observed"):
        paths = glob.glob(os.path.join(dfl_lib.DDIR, f"DFL_{kind}_*DFL-MAT-{gid}.xml"))
        if len(paths) != 1:
            raise FileNotFoundError(f"expected one {kind} file for {gid}; run scripts/download_dfl.py")
        h.update(os.path.basename(paths[0]).encode())
        _sha_file(paths[0], h)
    for p in CODE_FILES:
        h.update(os.path.basename(p).encode())
        _sha_file(p, h)
    return h.hexdigest()[:24]


def _save_atomic(path, arrays):
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def _match_features(gid, key, counts=None):
    path = os.path.join(CACHE_DIR, f"feat_{gid}_{key}.npz")
    if os.path.exists(path):
        z = np.load(path)
        log(f"{gid}: features from cache")
        return {k: z[k] for k in z.files}
    d = _featurize(gid, counts)
    os.makedirs(CACHE_DIR, exist_ok=True)
    _save_atomic(path, d)
    return d


# ----------------------------------------------------------------------------- training (exp059)
def _training_rows(mats):
    """Subsampled training rows (every STEP-th frame, alive codes 0/1) of all matches, in GIDS order."""
    Xf, yf, Xb, yb, n_alive, n_away = [], [], [], [], 0, 0
    for d in mats:
        n = len(d["codes"])
        alive = d["play"] & np.isin(d["codes"], (0, 1))
        sub = np.zeros(n, bool)
        sub[::STEP] = True
        y = (d["codes"] == 1).astype(np.int8)
        idx_f = np.flatnonzero(alive & sub)
        idx_b = np.flatnonzero(alive & sub & d["native"])
        Xf.append(d["X_free"][idx_f])
        yf.append(y[idx_f])
        Xb.append(d["X_ball"][idx_b])
        yb.append(y[idx_b])
        n_alive += int(alive.sum())
        n_away += int(np.sum(alive & (d["codes"] == 1)))
    return dict(Xf=np.concatenate(Xf), yf=np.concatenate(yf), Xb=np.concatenate(Xb), yb=np.concatenate(yb),
                prior=n_away / n_alive)


def _fit(X, y):
    """One fitted HistGradientBoostingClassifier per seed (exp059 fit_gbm)."""
    return [HistGradientBoostingClassifier(max_iter=MAX_ITER, random_state=s).fit(X, y) for s in SEEDS]


def _models(keys, rows, tag=None):
    """Fitted models, cached under a key of the match keys (which carry the degradation tag) and of the recipe."""
    h = hashlib.sha256(RECIPE_VERSION.encode())
    h.update(repr((SEEDS, STEP, MAX_ITER)).encode())
    h.update(repr(tag).encode())
    for k in keys:
        h.update(k.encode())
    path = os.path.join(CACHE_DIR, f"models_{h.hexdigest()[:24]}.pkl")
    if os.path.exists(path):
        with open(path, "rb") as f:
            log("models from cache")
            return pickle.load(f)
    models = dict(free=_fit(rows["Xf"], rows["yf"]), ball=_fit(rows["Xb"], rows["yb"]))
    os.makedirs(CACHE_DIR, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(models, f)
    os.replace(tmp, path)
    log("models fitted and cached")
    return models


def _predict(clfs, X):
    """P(away): average over the seeds (float64 accumulation, float32 result), as exp059 mean_proba."""
    p = np.zeros(len(X), np.float64)
    for clf in clfs:
        p += clf.predict_proba(X)[:, 1]
    return (p / len(clfs)).astype(np.float32)


def real_team_emissions(X_free, names_free, X_ball, names_ball, degrade=False):
    """P_free_real and P_ball_real on the rows of X_free / X_ball, and the away prior of the training set.

    names_free / names_ball must equal the DFL feature names (the same families in the same order).
    degrade=True trains on the DFL players degraded like the BAR-ATH camera (v7b)."""
    counts = barath_counts() if degrade else None
    tag = _degrade_tag(counts) if degrade else None
    keys = [_match_key(g, tag) for g in GIDS]
    mats = [_match_features(g, k, counts) for g, k in zip(GIDS, keys)]
    for d in mats:
        if list(d["names_free"]) != list(names_free) or list(d["names_ball"]) != list(names_ball):
            raise ValueError("feature names differ between the DFL matches and the BAR-ATH inputs")
    rows = _training_rows(mats)
    del mats
    log(f"training rows: free {len(rows['yf'])}, ball {len(rows['yb'])}, away prior {rows['prior']:.4f}")
    models = _models(keys, rows, tag)
    p_free = _predict(models["free"], X_free)
    p_ball = _predict(models["ball"], X_ball)
    return p_free, p_ball, float(rows["prior"])
