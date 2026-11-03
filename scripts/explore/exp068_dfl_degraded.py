"""exp-068 part A: DFL/IDSSE pipeline inputs with players degraded like the BAR-ATH camera tracking.

Same recipe as exp057 (cleaning, smoothing, 14-column packing, features, v6-style pseudo-label GBMs,
dead models, reference), except that the smoothed player positions are first thinned with
deadlib.truncate_like (per 10 s block keep the k players closest in x to the play centroid, k drawn from
the BAR-ATH visible-player counts). Dropped players are NaN before packing, so they never reach the
features. The ball is not degraded.

Stages (one match per process; run them in this order):
    python scripts/explore/exp068_dfl_degraded.py match GID    steps 1-5: feat, probs, pdead, ref (degraded)
    python scripts/explore/exp068_dfl_degraded.py lomo GID     step 6a/6b: LOMO v7clean / v7deg for one match
    python scripts/explore/exp068_dfl_degraded.py models       step 6: all-7 model sets (clean, deg)
    python scripts/explore/exp068_dfl_degraded.py report       per-match table (reads files only)

Outputs in out/explore/exp068/dfl/ (models in out/explore/exp068/). The clean inputs, the dead models and
the clean reference come from out/explore/exp057/ and are not modified. Only aggregates are printed.
The BAR-ATH visible-player counts are read through exp026_v5.barath_inputs() and never printed.
"""
import gc
import os
import resource
import shutil
import sys
import time
import types
import warnings

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "scripts", "explore"))
sys.path.insert(0, os.path.join(ROOT, "src"))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

import dfl_lib  # noqa: E402
import featlib  # noqa: E402
import make_submission as ms  # noqa: E402
import exp057_dfl_inputs as e57  # noqa: E402  (import has no side effects; main is guarded)
from deadlib import base_signals, truncate_like  # noqa: E402
from exp026_metrica_features import (as_tracking, ball_families, free_families,  # noqa: E402
                                     periods_of, point_globals_at)
from exp026_v5 import SEEDS, STEP, barath_inputs, logit, oof, pseudo_labels  # noqa: E402

FPS = 25
GIDS = dfl_lib.MATCHES
OUT = os.path.join(ROOT, "out", "explore", "exp068", "dfl")
MODELS_DIR = os.path.join(ROOT, "out", "explore", "exp068")
BLOCK = 250  # frames (10 s), as truncate_like default in the Metrica recipe
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def peak_rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def clean_path(prefix, gid):
    return os.path.join(e57.OUT, f"{prefix}_{gid}.npz")


def deg_path(prefix, gid):
    return os.path.join(OUT, f"{prefix}_{gid}.npz")


def play_mask(periods, n):
    play = np.zeros(n, bool)
    for a, b in periods:
        play[a:b] = True
    return play


def provider_codes(g):
    """Same codes as exp057 step 6: 0 H, 1 A (alive with possession), 2 D, 3 X alive without possession."""
    st = g.status
    codes = np.full(len(st), 3, np.int8)
    codes[(st == 1) & (g.poss == 1)] = 0
    codes[(st == 1) & (g.poss == 2)] = 1
    codes[st != 1] = 2
    return codes


# ----------------------------------------------------------------------------- stage match
def match(gid):
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    i = GIDS.index(gid)
    rng = np.random.default_rng(1000 + i)
    g = dfl_lib.load_game(gid)
    n = len(g.period)
    pitch = tuple(float(v) for v in g.info["pitch"])
    L, W = pitch
    periods = periods_of(g)
    play = np.isin(g.period, (1, 2))
    st = g.status
    log(f"=== {gid} {g.info.get('title', '')}: {n} frames, periods {periods}, slots {g.xy.shape[1]}")

    # 1. ball (label-free cleaning, as exp057)
    ball, frozen = e57.clean_ball(g.ball)
    native = np.isfinite(ball[:, 0])

    # 2. smoothing, then the camera-like degradation of the players
    xy_s = e57.smooth_players(g.xy)
    _, counts = barath_inputs()
    counts = np.asarray(counts)
    vis_before = np.isfinite(xy_s[..., 0]).sum(1)
    xy_d = truncate_like(xy_s, counts, block=BLOCK, rng=rng)
    del xy_s
    vis_after = np.isfinite(xy_d[..., 0]).sum(1)
    pb, pa = vis_before[play], vis_after[play]
    log(f"visible players per play frame, before -> after: mean {pb.mean():.2f} -> {pa.mean():.2f}, "
        f"p5 {np.percentile(pb, 5):.1f} -> {np.percentile(pa, 5):.1f}; "
        f"BAR-ATH counts mean {counts.mean():.2f}, p5 {np.percentile(counts, 5):.1f}; "
        f"player-frames dropped {1 - pa.sum() / pb.sum():.1%}")

    # 3. packing and features (dropped players are NaN, so compact_team skips them)
    xy14, team14, fb, maxon = e57.pack_teams(xy_d, g.team)
    lost = int(vis_after.sum() - np.isfinite(xy14[..., 0]).sum())
    log(f"packing: max on pitch per team (degraded) {maxon[0]}/{maxon[1]}; player-frames lost by packing "
        f"{lost}; column fallbacks {fb}")
    tr = as_tracking(types.SimpleNamespace(xy=xy14, team=team14, ball=ball, period=g.period))
    point_globals_at(tr, periods)
    Xf, nf = free_families(tr)
    Xb, nb = ball_families()
    ref57 = np.load(clean_path("feat", gid))
    if list(ref57["names_free"]) != [str(x) for x in nf] or list(ref57["names_ball"]) != [str(x) for x in nb]:
        raise ValueError("feature names differ from the exp057 clean inputs")
    if Xf.shape[1] != ref57["X_free"].shape[1] or Xb.shape[1] != ref57["X_ball"].shape[1]:
        raise ValueError("feature widths differ from the exp057 clean inputs")
    d = tr.distancia_al_balon()
    dmin = np.nanmin(np.where(np.isfinite(d), d, np.inf), 1)
    near = tr.mas_cercano_al_balon()
    near_team = np.where(near >= 0, tr.equipo[np.clip(near, 0, None)], -1).astype(np.int8)
    sign = featlib.attack_sign(tr)
    np.savez_compressed(deg_path("feat", gid), X_free=Xf, X_ball=Xb, names_free=np.array(nf),
                        names_ball=np.array(nb), dmin=dmin.astype(np.float32), near_team=near_team,
                        periods=np.array(periods), attack_sign=sign)
    del d, near, tr, xy14, ref57
    log(f"features saved ({time.time() - t0:.0f}s)")

    # 4. v6-style within-match pseudo-label models (exp057 recipe, degraded features)
    team_b = pseudo_labels(dmin, near_team, native, periods)
    train = play & native & (team_b >= 0)
    y = (team_b == 1).astype(np.int8)
    prior = float(np.mean(y[train]))
    p_free = np.mean([oof(Xf, y, train, play, s) for s in SEEDS], 0).astype(np.float32)
    p_ball = np.mean([oof(Xb, y, train, play, s) for s in SEEDS], 0).astype(np.float32)
    team_m = featlib.timed_team_labels(dmin, near_team, native, periods, "mid")
    train_m = play & native & (team_m >= 0)
    y_m = (team_m == 1).astype(np.int8)
    prior_mid = float(np.mean(y_m[train_m]))
    p_ball_mid = np.mean([oof(Xb, y_m, train_m, play, s) for s in SEEDS], 0).astype(np.float32)
    np.savez_compressed(deg_path("probs", gid), p_free=p_free, p_ball_base=p_ball, p_ball_mid=p_ball_mid,
                        prior=np.float32(prior), prior_mid=np.float32(prior_mid), native=native,
                        team_pseudo=team_b)
    del Xf, Xb, team_m, y_m, train_m
    log(f"probability models done ({time.time() - t0:.0f}s)")

    # 5. P(dead) from the base signals of the degraded players, dead models of exp057 (Metrica)
    models = e57.dead_models()
    bs = base_signals(xy_d, g.team, pitch)
    if list(bs.columns) != models["cols"]:
        raise ValueError("base signal columns differ from the exp-055 cache")
    pdead = {}
    for dname, wins, mfut in e57.DEAD_MODELS:
        clf = models[dname][0]
        F = e57.make_ctx(bs.values.astype(np.float32), models["cols"], wins, mfut)
        pdead[dname] = clf.predict_proba(F)[:, 1].astype(np.float32)
        del F
    np.savez_compressed(deg_path("pdead", gid), p_dead_w32=pdead["real_w32"], p_dead_w8=pdead["real_w8"])
    del bs, xy_d, pdead

    # 6. reference: copied from exp057 after checking that it matches the recomputed clean arrays
    codes = provider_codes(g)
    with np.errstate(invalid="ignore"):
        ball_out = ((ball[:, 0] < -ms.OUT_MARGIN) | (ball[:, 0] > L + ms.OUT_MARGIN)
                    | (ball[:, 1] < -ms.OUT_MARGIN) | (ball[:, 1] > W + ms.OUT_MARGIN))
    ref57 = np.load(clean_path("ref", gid))
    checks = dict(
        ball=np.allclose(ball, ref57["ball"], equal_nan=True),
        native=np.array_equal(native, ref57["native"]),
        codes=np.array_equal(codes, ref57["codes"]),
        ball_out=np.array_equal(ball_out, ref57["ball_out"]),
        periods=np.array_equal(np.array(periods), ref57["periods"]),
    )
    if not all(checks.values()):
        raise ValueError(f"reference mismatch with exp057: {checks}")
    shutil.copyfile(clean_path("ref", gid), deg_path("ref", gid))
    log(f"reference copied from exp057, checks {all(checks.values())}")

    # sanity, aggregates only
    alive = play & (st == 1)
    lab = alive & np.isin(codes, (0, 1))
    m = lab & (team_b >= 0)
    acc = float(np.mean(team_b[m] == codes[m]))
    log(f"pseudo-labels (degraded): coverage {m.sum() / lab.sum():.3f}, accuracy vs provider {acc:.3f}; "
        f"prior {prior:.3f}, prior_mid {prior_mid:.3f}")
    np.savez_compressed(os.path.join(OUT, f"stats_{gid}.npz"), vis_before=vis_before[play].astype(np.int16),
                        vis_after=vis_after[play].astype(np.int16), lost=np.int64(lost),
                        dropped_share=np.float64(1 - pa.sum() / pb.sum()))
    runtime = time.time() - t0
    log(f"done: runtime {runtime:.0f}s, peak RSS {peak_rss():.0f} MB")
    gc.collect()


# ----------------------------------------------------------------------------- v7 models
def train_block(gid, src):
    """Subsampled training rows (every STEP-th frame) of one match, clean or degraded features."""
    ref = np.load(clean_path("ref", gid))  # identical to the degraded copy (checked in match)
    codes = ref["codes"].astype(np.int8)
    periods = [(int(a), int(b)) for a, b in ref["periods"]]
    play = play_mask(periods, len(codes))
    native = ref["native"].astype(bool)
    alive = play & np.isin(codes, (0, 1))
    sub = np.zeros(len(codes), bool)
    sub[::STEP] = True
    yy = (codes == 1).astype(np.int8)
    idx_f = np.flatnonzero(alive & sub)
    idx_b = np.flatnonzero(alive & sub & native)
    f = np.load(clean_path("feat", gid) if src == "clean" else deg_path("feat", gid))
    out = dict(Xf=f["X_free"][idx_f], yf=yy[idx_f], Xb=f["X_ball"][idx_b], yb=yy[idx_b],
               n_alive=int(alive.sum()), n_alive_away=int(np.sum(alive & (codes == 1))))
    del f
    return out


def stack(blocks):
    return dict(Xf=np.concatenate([b["Xf"] for b in blocks]), yf=np.concatenate([b["yf"] for b in blocks]),
                Xb=np.concatenate([b["Xb"] for b in blocks]), yb=np.concatenate([b["yb"] for b in blocks]),
                prior=sum(b["n_alive_away"] for b in blocks) / sum(b["n_alive"] for b in blocks))


def fit_models(S):
    """Three seeds per target, same settings as exp059 (HistGradientBoosting, max_iter 200)."""
    cf = [HistGradientBoostingClassifier(max_iter=200, random_state=s).fit(S["Xf"], S["yf"]) for s in SEEDS]
    cb = [HistGradientBoostingClassifier(max_iter=200, random_state=s).fit(S["Xb"], S["yb"]) for s in SEEDS]
    return cf, cb


def predict(clfs, X):
    p = np.zeros(len(X), np.float64)
    for c in clfs:
        p += c.predict_proba(X)[:, 1]
    return (p / len(clfs)).astype(np.float32)


def load_feats(gid, src):
    f = np.load(clean_path("feat", gid) if src == "clean" else deg_path("feat", gid))
    return f["X_free"], f["X_ball"]


def lomo(gid):
    t0 = time.time()
    path = os.path.join(OUT, f"lomo_{gid}.npz")
    if os.path.exists(path):
        log(f"{gid}: cached, skip")
        return
    tr = [o for o in GIDS if o != gid]
    res = {}
    prior = None
    Xf_d, Xb_d = load_feats(gid, "deg")  # held-out, degraded
    for src in ("clean", "deg"):
        S = stack([train_block(o, src) for o in tr])
        prior = S["prior"]
        cf, cb = fit_models(S)
        del S
        res[f"p_free_v7{src}"] = predict(cf, Xf_d)
        res[f"p_ball_v7{src}"] = predict(cb, Xb_d)
        log(f"{gid}: v7{src} trained on {len(tr)} matches, applied to degraded held-out features "
            f"({time.time() - t0:.0f}s)")
        del cf, cb
        gc.collect()
    np.savez_compressed(path, prior_train=np.float32(prior), **res)
    log(f"{gid}: done, peak RSS {peak_rss():.0f} MB")


def models():
    os.makedirs(MODELS_DIR, exist_ok=True)
    names = np.load(deg_path("feat", GIDS[0]))
    for src in ("clean", "deg"):
        S = stack([train_block(o, src) for o in GIDS])
        cf, cb = fit_models(S)
        joblib.dump(dict(free=cf, ball=cb, prior=S["prior"], seeds=SEEDS, source=src,
                         names_free=[str(x) for x in names["names_free"]],
                         names_ball=[str(x) for x in names["names_ball"]], n_train_free=len(S["yf"]),
                         n_train_ball=len(S["yb"])),
                    os.path.join(MODELS_DIR, f"models_{src}.pkl"), compress=3)
        log(f"models_{src}.pkl saved: free {len(S['yf'])} rows, ball {len(S['yb'])} rows, prior {S['prior']:.3f}")
        del S, cf, cb
        gc.collect()
    log(f"peak RSS {peak_rss():.0f} MB")


# ----------------------------------------------------------------------------- report
def auc(y, p):
    ok = np.isfinite(p)
    return roc_auc_score(y[ok], p[ok])


def report():
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    rows = []
    for gid in GIDS:
        ref = np.load(deg_path("ref", gid))
        codes = ref["codes"].astype(np.int8)
        st = ref["status"]
        periods = [(int(a), int(b)) for a, b in ref["periods"]]
        play = play_mask(periods, len(codes))
        native = ref["native"].astype(bool)
        pr = np.load(deg_path("probs", gid))
        pdz = np.load(deg_path("pdead", gid))
        lo = np.load(os.path.join(OUT, f"lomo_{gid}.npz"))
        st_z = np.load(os.path.join(OUT, f"stats_{gid}.npz"))
        fc = np.load(clean_path("feat", gid))
        clean_team = pseudo_labels(fc["dmin"], fc["near_team"], ref["native"].astype(bool), periods)
        alive = play & (st == 1)
        lab = alive & np.isin(codes, (0, 1))
        y = codes == 1
        m_nat = lab & native
        b6 = 0.5 * logit(pr["p_ball_base"]) + 0.5 * logit(pr["p_ball_mid"])
        ev = play & (st >= 0)
        dead = (st[ev] == 0).astype(int)
        cl_dead = np.load(clean_path("pdead", gid))
        cl_pf = np.load(clean_path("probs", gid))["p_free"]
        cl_pb = 0.5 * logit(np.load(clean_path("probs", gid))["p_ball_base"]) + \
            0.5 * logit(np.load(clean_path("probs", gid))["p_ball_mid"])
        mt = {}
        for name, tm in (("clean", clean_team), ("deg", pr["team_pseudo"])):
            k = lab & (tm >= 0)
            mt[name] = float(np.mean(tm[k] == codes[k])) if k.any() else np.nan
        rows.append(dict(
            gid=gid,
            vis_mean_before=float(st_z["vis_before"].mean()), vis_mean_after=float(st_z["vis_after"].mean()),
            vis_p5_before=float(np.percentile(st_z["vis_before"], 5)),
            vis_p5_after=float(np.percentile(st_z["vis_after"], 5)),
            pl_acc_clean=mt["clean"], pl_acc_deg=mt["deg"],
            auc_free_v6_clean=auc(y[lab], cl_pf[lab]), auc_free_v6=auc(y[lab], pr["p_free"][lab]),
            auc_free_v7clean=auc(y[lab], lo["p_free_v7clean"][lab]),
            auc_free_v7deg=auc(y[lab], lo["p_free_v7deg"][lab]),
            auc_ball_v6_clean=auc(y[m_nat], cl_pb[m_nat]), auc_ball_v6=auc(y[m_nat], b6[m_nat]),
            auc_ball_v7clean=auc(y[m_nat], lo["p_ball_v7clean"][m_nat]),
            auc_ball_v7deg=auc(y[m_nat], lo["p_ball_v7deg"][m_nat]),
            auc_dead_w8_clean=auc(dead, cl_dead["p_dead_w8"][ev]),
            auc_dead_w8=auc(dead, pdz["p_dead_w8"][ev]),
        ))
    df = pd.DataFrame(rows).set_index("gid")
    df.to_csv(os.path.join(OUT, "report.csv"))
    print(df.round(3).T.to_string(), flush=True)


def main(argv):
    if not argv:
        raise SystemExit(__doc__)
    cmd, rest = argv[0], argv[1:]
    if cmd == "match":
        match(rest[0])
    elif cmd == "lomo":
        lomo(rest[0])
    elif cmd == "models":
        models()
    elif cmd == "report":
        report()
    else:
        raise SystemExit(f"unknown stage {cmd}")


if __name__ == "__main__":
    main(sys.argv[1:])
