"""exp-068 part B: judge v6 vs v7 on the 3 Metrica matches with players DEGRADED like our camera-based BAR-ATH tracking.

Degradation: deadlib.truncate_like(g.xy, BAR-ATH visible-player counts, rng=default_rng(2000 + gid)).
The ball, the GTs, the masks and the dead-ball episodes stay CLEAN (they are the judge's ground truth and
the native ball); only the player-derived inputs are degraded:
  feat    exp026 features (free + ball families, dmin, near_team) recomputed on the degraded players
  models  v6 within-match models on the degraded features (exp026 base + exp027 mid pseudo-labels)
  dead    real_w8 LOMO P(dead): trained on the other two games' clean + tr_real signals (exp055 cache),
          predicted on the base signals of the degraded players of the held-out game
  apply   v7clean / v7deg: models_clean.pkl / models_deg.pkl (exp068 part A) on the degraded features
  judge   exp062 part B judge (aligned masks, cross/mid GTs, decode_cfg T 0.85, prior: DFL training prior
          for v7, Metrica pseudo prior for v6)

Stages run one at a time (memory), per-game caches in out/explore/exp068/metrica/:
    OMP_NUM_THREADS=2 uv run python scripts/explore/exp068_metrica_degraded.py feat
    OMP_NUM_THREADS=2 uv run python scripts/explore/exp068_metrica_degraded.py models
    OMP_NUM_THREADS=2 uv run python scripts/explore/exp068_metrica_degraded.py dead
    OMP_NUM_THREADS=2 uv run python scripts/explore/exp068_metrica_degraded.py judge
Only aggregates are printed.
"""
import copy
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

import exp026_metrica_features as e26f  # noqa: E402
import exp026_v5 as e26  # noqa: E402
import exp055_dead_and_lag_fixes as e55  # noqa: E402
import exp062_metrica_real_labels as e62  # noqa: E402
import rv03_metrica_official_gt as rv03  # noqa: E402
import rvlib  # noqa: E402
from deadlib import base_signals, truncate_like  # noqa: E402
from featlib import timed_team_labels  # noqa: E402
from metrica_lib import PITCH, load_game, possession_codes  # noqa: E402
from make_submission import OUT_MARGIN  # noqa: E402
from common import pm  # noqa: E402

GIDS = (1, 2, 3)
EXP026 = os.path.join(ROOT, "out", "explore")
EXP055 = os.path.join(ROOT, "out", "explore", "exp055")
EXP062 = os.path.join(ROOT, "out", "explore", "exp062")
OUT = os.path.join(ROOT, "out", "explore", "exp068", "metrica")
MODELS_DIR = os.path.join(ROOT, "out", "explore", "exp068")
WINS, MFUT = (1, 2, 4, 8), 8  # real_w8
TEMP = 0.85
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def peak_rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def p(name):
    return os.path.join(OUT, name)


def degraded_game(g, counts, gid):
    """Clean game with the players truncated like the camera (ball and everything else unchanged)."""
    gd = copy.copy(g)
    gd.xy = truncate_like(g.xy, counts, rng=np.random.default_rng(2000 + gid))
    return gd


def visible(xy, play):
    return np.isfinite(xy[..., 0]).sum(1)[play]


# ----------------------------------------------------------------------------- stage feat
def stage_feat():
    os.makedirs(OUT, exist_ok=True)
    _, counts = e26.barath_inputs()
    zs = np.load(os.path.join(EXP055, "base_signals_cache.npz"))
    cols = list(zs["cols"])
    for gid in GIDS:
        g = load_game(gid)
        play = g.period > 0
        z = np.load(os.path.join(EXP026, f"exp026_game{gid}.npz"))
        periods = [tuple(map(int, q)) for q in z["periods"]]
        gd = degraded_game(g, counts, gid)
        v0, v1 = visible(g.xy, play), visible(gd.xy, play)
        log(f"game {gid}: visible players before mean {v0.mean():.2f} p5 {np.percentile(v0, 5):.1f}; "
            f"after mean {v1.mean():.2f} p5 {np.percentile(v1, 5):.1f}")
        tr = e26f.as_tracking(gd)
        e26f.point_globals_at(tr, periods)
        Xf, nf = e26f.free_families(tr)
        Xb, nb = e26f.ball_families()
        if nf != [str(x) for x in z["names_free"]] or nb != [str(x) for x in z["names_ball"]]:
            raise ValueError("feature names differ from exp026")
        d = tr.distancia_al_balon()
        dmin = np.nanmin(np.where(np.isfinite(d), d, np.inf), 1).astype(np.float32)
        near = tr.mas_cercano_al_balon()
        near_team = np.where(near >= 0, tr.equipo[np.clip(near, 0, None)], -1).astype(np.int8)
        np.savez_compressed(p(f"feat_deg_{gid}.npz"), X_free=Xf, X_ball=Xb, names_free=np.array(nf),
                            names_ball=np.array(nb), dmin=dmin, near_team=near_team, periods=np.array(periods))
        log(f"game {gid}: degraded features free {Xf.shape}, ball {Xb.shape}, names equal exp026")
        del tr, d, near, Xf, Xb
        base = base_signals(gd.xy, g.team, PITCH)
        assert list(base.columns) == cols
        np.save(p(f"base_deg_{gid}.npy"), base.values.astype(np.float32))
        # provenance of the cache's tr_real: same truncation with the BAR-ATH counts and rng=default_rng(gid)?
        ref_tr = base_signals(truncate_like(g.xy, counts, rng=np.random.default_rng(gid)), g.team, PITCH)
        same = np.allclose(ref_tr.values.astype(np.float32), zs[f"g{gid}_tr_real"], atol=1e-4, equal_nan=True)
        log(f"game {gid}: cache g{gid}_tr_real reproduced by truncate_like(BAR counts, rng={gid}): {same}")
        del gd, g, base, ref_tr
    log(f"feat done, peak RSS {peak_rss():.0f} MB")


# ----------------------------------------------------------------------------- stage models (v6, degraded)
def stage_models():
    _, counts = e26.barath_inputs()
    for gid in GIDS:
        g = load_game(gid)
        play = g.period > 0
        native = np.isfinite(g.ball[:, 0])
        z = np.load(p(f"feat_deg_{gid}.npz"))
        periods = [tuple(map(int, q)) for q in z["periods"]]
        Xf, Xb, dmin, near_team = z["X_free"], z["X_ball"], z["dmin"], z["near_team"]
        team = e26.pseudo_labels(dmin, near_team, native, periods)
        train = play & native & (team >= 0)
        y = (team == 1).astype(np.int8)
        prior = float(np.mean(y[train]))
        pf_b = np.mean([e26.oof(Xf, y, train, play, s) for s in e26.SEEDS], 0).astype(np.float32)
        pb_b = np.mean([e26.oof(Xb, y, train, play, s) for s in e26.SEEDS], 0).astype(np.float32)
        team_m = timed_team_labels(dmin, near_team, native, periods, "mid")
        train_m = play & native & (team_m >= 0)
        y_m = (team_m == 1).astype(np.int8)
        pb_m = np.mean([e26.oof(Xb, y_m, train_m, play, s) for s in e26.SEEDS], 0).astype(np.float32)
        np.savez_compressed(p(f"probs_deg_{gid}.npz"), p_free=pf_b, p_ball=pb_b, p_ball_mid=pb_m,
                            prior_pseudo=np.float64(prior))
        # sanity: accuracy against the event GT on alive frames, clean (exp026 cache) vs degraded
        gt = possession_codes(g)
        gt[~play] = 3
        alive = play & (gt < 2)
        c = np.load(os.path.join(EXP026, f"exp026_probs_game{gid}.npz"))
        acc = lambda pp, m: float(np.mean((pp[m] > 0.5) == (gt[m] == 1)))  # noqa: E731
        log(f"game {gid}: pseudo prior deg {prior:.3f} (clean {float(np.mean((e26.pseudo_labels(np.load(os.path.join(EXP026, f'exp026_game{gid}.npz'))['dmin'], np.load(os.path.join(EXP026, f'exp026_game{gid}.npz'))['near_team'], native, periods)[play & native] == 1))):.3f}); "
            f"P_free acc alive clean {acc(c['p_free'], alive):.3f} deg {acc(pf_b, alive):.3f}; "
            f"P_ball acc (ball) clean {acc(c['p_ball'], alive & native):.3f} deg {acc(pb_b, alive & native):.3f}; "
            f"P_ball_mid acc deg {acc(pb_m, alive & native):.3f}")
        del g, z, Xf, Xb
    log(f"models done, peak RSS {peak_rss():.0f} MB")


# ----------------------------------------------------------------------------- stage dead (real_w8 LOMO)
def stage_dead():
    zs = np.load(os.path.join(EXP055, "base_signals_cache.npz"))
    cols = list(zs["cols"])
    tr_X, tr_y = {}, {}
    for gid in GIDS:
        pl, dd = zs[f"g{gid}_play"], zs[f"g{gid}_dead"]
        Fc = e55.make_ctx(zs[f"g{gid}_clean"], cols, WINS, MFUT)
        Ft = e55.make_ctx(zs[f"g{gid}_tr_real"], cols, WINS, MFUT)
        tr_X[gid] = np.concatenate([Fc[pl][::5], Ft[pl][::5]])
        tr_y[gid] = np.concatenate([dd[pl][::5], dd[pl][::5]])
    from sklearn.ensemble import HistGradientBoostingClassifier
    pd_deg, pd_clean = {}, {}
    for gid in GIDS:
        others = [o for o in GIDS if o != gid]
        clf = HistGradientBoostingClassifier(max_iter=300, random_state=0).fit(
            np.concatenate([tr_X[o] for o in others]), np.concatenate([tr_y[o] for o in others]))
        Xd = e55.make_ctx(np.load(p(f"base_deg_{gid}.npy")), cols, WINS, MFUT)
        pd_deg[gid] = clf.predict_proba(Xd)[:, 1].astype(np.float32)
        pd_clean[gid] = clf.predict_proba(e55.make_ctx(zs[f"g{gid}_clean"], cols, WINS, MFUT))[:, 1].astype(np.float32)
        np.save(p(f"pdead_deg_{gid}.npy"), pd_deg[gid])
        log(f"game {gid}: p_dead mean clean {pd_clean[gid].mean():.3f} deg {pd_deg[gid].mean():.3f}")
    # reuse check: clean LOMO probabilities equal exp062's routine (same model, same inputs)
    ref = e62.metrica_lomo_pdead(zs, cols)
    log("check: clean LOMO p_dead equals exp062 routine: "
        + str({g: bool(np.allclose(ref[g], pd_clean[g], atol=1e-5)) for g in GIDS}))
    log(f"dead done, peak RSS {peak_rss():.0f} MB")

# ----------------------------------------------------------------------------- stage judge
def dfl_predict(clfs, X):
    """Mean P(away) over the seeds (same averaging as exp068_dfl_degraded.predict)."""
    p = np.zeros(len(X), np.float64)
    for c in clfs:
        p += c.predict_proba(X)[:, 1]
    return (p / len(clfs)).astype(np.float32)


def stage_judge():
    import joblib
    bar_bv = e26.barath_inputs()[0].astype(bool)
    models = {src: joblib.load(os.path.join(MODELS_DIR, f"models_{src}.pkl")) for src in ("clean", "deg")}
    for src, m in models.items():
        assert m["names_free"] == [str(x) for x in np.load(p("feat_deg_1.npz"))["names_free"]]
        assert m["names_ball"] == [str(x) for x in np.load(p("feat_deg_1.npz"))["names_ball"]]
        log(f"models_{src}: prior {m['prior']:.4f}, free rows {m['n_train_free']}, ball rows {m['n_train_ball']}")
    gms = {}
    for gid in GIDS:
        g = load_game(gid)  # clean game: ground truth, masks, dead episodes, native ball
        play = g.period > 0
        z = np.load(os.path.join(EXP026, f"exp026_game{gid}.npz"))
        periods = [tuple(map(int, q)) for q in z["periods"]]
        gts, _ = rv03.official_style_gts(g)
        for k in gts:
            gts[k][~play] = 3
        native = np.isfinite(g.ball[:, 0])
        amasks = rv03.aligned_masks(g, native, periods, bar_bv)
        L, W = PITCH
        bx, by = g.ball[:, 0], g.ball[:, 1]
        with np.errstate(invalid="ignore"):
            ball_out = ((bx < -OUT_MARGIN) | (bx > L + OUT_MARGIN) | (by < -OUT_MARGIN) | (by > W + OUT_MARGIN))
        pr = np.load(p(f"probs_deg_{gid}.npz"))
        fd = np.load(p(f"feat_deg_{gid}.npz"))
        gms[gid] = dict(g=g, gid=gid, periods=periods, play=play, gts=gts, native=native, amasks=amasks,
                        ball_out=ball_out, blocks=rvlib.block_starts(periods), pdead=np.load(p(f"pdead_deg_{gid}.npy")),
                        pr=dict(pr), Xf=fd["X_free"], Xb=fd["X_ball"])
        del fd
    specs = {}
    for gid, gm in gms.items():
        pr = gm["pr"]
        lb6 = 0.5 * e26.logit(pr["p_ball"]) + 0.5 * e26.logit(pr["p_ball_mid"])
        prior6 = float(pr["prior_pseudo"])
        specs.setdefault("v6deg (ref)", {})[gid] = (
            e26.sig(lb6 + e26.logit(pr["p_free"]) - e26.logit(prior6)), pr["p_free"], prior6)
        for src, m in models.items():
            pf7 = dfl_predict(m["free"], gm["Xf"])
            pb7 = dfl_predict(m["ball"], gm["Xb"])
            prior7 = float(m["prior"])
            specs.setdefault(f"v7{src}", {})[gid] = (e26.sig(e26.logit(pb7) + e26.logit(pf7) - e26.logit(prior7)),
                                                     pf7, prior7)
    res = {}
    for label, per_game in specs.items():
        res[label] = {}
        for gid in GIDS:
            pv, pf, prior = per_game[gid]
            gm = gms[gid]
            res[label][gid] = e62.eval_game(gm, pv, pf, prior, gm["pdead"])
            log(f"{label} game {gid}: aligned cross {res[label][gid]['aln_c']:.4f}, prior {prior:.3f}, "
                f"peak RSS {peak_rss():.0f} MB")
    # diagnostic: does the dead state (D) of the native decode differ between variants? (aggregate only)
    from exp053_short_spells import decode_cfg
    dmask = {}
    for label, per_game in specs.items():
        for gid in GIDS:
            pv, pf, prior = per_game[gid]
            gm = gms[gid]
            pred = decode_cfg(np.where(gm["native"], pv, pf), gm["pdead"], prior, gm["periods"], gm["native"],
                              gm["ball_out"], TEMP, 3.0, 4.0, 1.0)
            dmask[(label, gid)] = pred == 2
    for label in specs:
        log(f"{label}: D share (native decode) " + " ".join(
            f"g{gid} {dmask[(label, gid)][gms[gid]['play']].mean():.4f}" for gid in GIDS)
            + "; D mask disagreement vs v6deg " + " ".join(
            f"g{gid} {np.mean(dmask[(label, gid)] != dmask[('v6deg (ref)', gid)]):.5f}" for gid in GIDS))
    ref = res["v6deg (ref)"]
    ref_c = np.array([ref[g]["aln_c"] for g in GIDS])
    ref_blk = np.concatenate([ref[g]["blocks"] for g in GIDS])
    rows = []
    for label, per in res.items():
        out = dict(variant=label, game="mean3")
        rows_game = []
        for gid in GIDS:
            ac = per[gid]["aln_c"]
            rows_game.append(dict(variant=label, game=str(gid), native_cross=per[gid]["nat"], aln_cross=ac,
                                  aln_mid=per[gid]["aln_m"], delta_aln_cross=ac - ref[gid]["aln_c"],
                                  D_epF1=per[gid]["ep"], poss_pm_pred=per[gid]["poss"], poss_pm_gt=per[gid]["poss_gt"]))
        nat = np.array([per[g]["nat"] for g in GIDS])
        ac = np.array([per[g]["aln_c"] for g in GIDS])
        am = np.array([per[g]["aln_m"] for g in GIDS])
        ep = np.array([per[g]["ep"] for g in GIDS])
        blk = np.concatenate([per[g]["blocks"] for g in GIDS])
        lags = np.concatenate([per[g]["lags"] for g in GIDS])
        d_m = ac - ref_c
        d_b = blk - ref_blk
        out.update(native_cross=nat.mean(), aln_cross=ac.mean(), aln_mid=am.mean(), delta_aln_cross=d_m.mean(),
                   match_WL=f"{int((d_m > 1e-9).sum())}/{int((d_m < -1e-9).sum())}",
                   block_WL=f"{int((d_b > 1e-9).sum())}/{int((d_b < -1e-9).sum())}",
                   D_epF1=ep.mean(), lag_med_s=float(np.median(lags)) if len(lags) else np.nan,
                   lag_gt15=float(np.mean(np.abs(lags) > 1.5)) if len(lags) else np.nan,
                   poss_pm_pred=np.mean([per[g]["poss"] for g in GIDS]),
                   poss_pm_gt=np.mean([per[g]["poss_gt"] for g in GIDS]), n_blocks=len(blk))
        rows.append(out)
        rows += rows_game
    # clean-player anchors from exp062 (means only)
    anc = pd.read_csv(os.path.join(EXP062, "metrica_rv3.csv"))
    for _, r in anc[anc.variant.isin(["v6 (ref)"]) | ((anc.variant == "R_both") & (anc.prior == "DFL training"))].iterrows():
        rows.append(dict(variant=f"{r.variant} CLEAN [exp062]", game="mean3", native_cross=r.native_cross,
                         aln_cross=r.aln_cross, aln_mid=r.aln_mid, delta_aln_cross=r.delta_aln_cross,
                         match_WL=r.match_WL, block_WL=r.block_WL, D_epF1=r.D_epF1, lag_med_s=r.lag_med_s,
                         lag_gt15=r.lag_gt15, poss_pm_pred=r.poss_pm_pred, poss_pm_gt=r.poss_pm_gt,
                         n_blocks=r.n_blocks))
    df = pd.DataFrame(rows)
    df.to_csv(p("rv3.csv"), index=False)
    pd.set_option("display.width", 260)
    pd.set_option("display.max_columns", 30)
    print(df.round(4).to_string(index=False), flush=True)
    log(f"judge done, peak RSS {peak_rss():.0f} MB")


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else ""
    if stage == "feat":
        stage_feat()
    elif stage == "models":
        stage_models()
    elif stage == "dead":
        stage_dead()
    elif stage == "judge":
        stage_judge()
    else:
        raise SystemExit(__doc__)
