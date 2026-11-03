"""exp-063: team emissions trained on the REAL DFL provider labels (exp-059 recipe, all 7 matches) applied to
BAR-ATH, decoded with v6's decoder and dead model, plus the RV2 self-consistency guard (exp-055 protocol).

Feasibility + guard step, NOT a submission. Stages (cached in out/explore/exp063/):
  features  166 free (5 fe_geometry families, exp026 free_families) and 54 ball (fb_ball families, exp026
            ball_families) on BAR-ATH. Ball features get v6's goalkeeper cleaning (gklib, exp-054), as in
            make_submission v6. Names are asserted equal to out/explore/exp057/feat_<gid>.npz.
  fit       P_free_real / P_ball_real on all 7 DFL matches (exp059 train_rows / stack_blocks / mean_proba),
            predicted on BAR-ATH.
  shift     domain-shift aggregates vs v6 emissions; permutation importance on one held-out DFL match;
            standardized mean difference DFL vs BAR-ATH for the top-10 features.
  decode    v6 reproduction check against out/submission/submission_v6.csv, then R_ball, R_free, R_both,
            R_both_blend with v6's decoder (T 0.6, dead model w8).
  guard     RV2 guard (rv02 masks: realistic, 50% hidden, 5 seeds) for v4 baseline, v6 and the R variants.

Public window: every aggregate excludes frames [LO, HI) (featlib.LO / featlib.HI). The RV2 guard has 20
blocks; block 0 is exactly the public window, so it is dropped: the guard is over 19 blocks.

Run from the repo root, one process at a time:
    OMP_NUM_THREADS=2 uv run python scripts/explore/exp063_barath_real_labels.py [stage ...]
Only aggregates are printed. Raw BAR-ATH rows are never printed.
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
from scipy.stats import spearmanr  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402

import featlib  # noqa: E402
import gklib  # noqa: E402
import make_submission as ms  # noqa: E402
import rvlib  # noqa: E402
import rv02_self_consistency as rv2  # noqa: E402
from common import pm  # noqa: E402
from exp057_dfl_judge import OUT as EXP057  # noqa: E402
from exp059_dfl_real_labels import GIDS, mean_proba, stack_blocks, train_rows  # noqa: E402

FPS = 25
OUT = os.path.join(ROOT, "out", "explore", "exp063")
EXP055 = os.path.join(ROOT, "out", "explore", "exp055")
FREE_FAMS = ("goalside", "shape", "convergence", "graph_intra", "space")  # order of exp026 free_families
V6_TEMP = 0.6  # make_submission V6_TEMP
V4_TEMP = 0.85
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def peak_rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def mem_available_gb():
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1024 / 1024
    return float("nan")


def wait_for_memory(need_gb=4.5, max_wait_s=1800, step_s=120):
    """Machine rule: a heavy step starts only with >= 4.5 GB available; otherwise wait 2 min, max 30 min."""
    waited = 0
    while mem_available_gb() < need_gb:
        if waited >= max_wait_s:
            raise SystemExit(f"memory stayed below {need_gb} GB for 30 min; stop")
        log(f"available {mem_available_gb():.1f} GB < {need_gb} GB; waiting 2 min")
        time.sleep(step_s)
        waited += step_s
    log(f"available {mem_available_gb():.1f} GB, starting heavy step")


def window_mask(n):
    w = np.zeros(n, bool)
    w[featlib.LO:featlib.HI] = True
    return w


def load_ref_names():
    ref = np.load(os.path.join(EXP057, f"feat_{GIDS[0]}.npz"))
    return [str(x) for x in ref["names_free"]], [str(x) for x in ref["names_ball"]]


# ----------------------------------------------------------------------------- stage features
def stage_features(m):
    path = os.path.join(OUT, "bar_feat.npz")
    if os.path.exists(path):
        log("features: cached, skip")
        return
    names_free_ref, names_ball_ref = load_ref_names()

    # free: the five fe_geometry families in exp026 order, cached by fe_geometry.py with the same code
    X_free, nf = [], []
    for fam in FREE_FAMS:
        z = np.load(os.path.join(featlib.FEAT_DIR, f"{fam}.npz"))
        X_free.append(z["X"])
        nf += [str(x) for x in z["names"]]
    X_free = np.concatenate(X_free, 1).astype(np.float32)
    ok_free = nf == names_free_ref
    log(f"free features {X_free.shape[1]} (DFL {len(names_free_ref)}), names equal: {ok_free}")
    assert ok_free, "free feature names differ from the DFL inputs"

    # ball: family order taken from the DFL names (exp026 ball_families order), then cached columns
    fams_b = list(dict.fromkeys(n.split(":")[0] for n in names_ball_ref))
    X_ball, nb = [], []
    for fam in fams_b:
        z = np.load(os.path.join(featlib.FEAT_DIR, f"{fam}.npz"))
        X_ball.append(z["X"])
        nb += [f"{fam}:{str(x)}" for x in z["names"]]
    X_ball = np.concatenate(X_ball, 1).astype(np.float32)
    ok_ball = nb == names_ball_ref
    log(f"ball features {X_ball.shape[1]} (DFL {len(names_ball_ref)}), names equal: {ok_ball}")
    assert ok_ball, "ball feature names differ from the DFL inputs"

    # v6 goalkeeper cleaning on the ball features (make_submission v6 path); it reads the periods globals
    periods = [tuple(int(v) for v in p) for p in m["periods"]]
    featlib.PLAY = periods
    featlib.HALVES = periods
    tr = featlib.load_tracking()
    tr_c, changed, stats = gklib.clean_goalkeepers(tr, periods)
    X_ball_cln = gklib.patch_ball_features(tr_c, X_ball, changed).astype(np.float32)
    log(f"GK cleaning: frames changed {changed.mean():.2%}; "
        f"ball columns changed on {np.mean(np.any(X_ball_cln != X_ball, 1)):.2%} of frames; "
        f"stats {stats}")
    np.savez_compressed(path, X_free=X_free, X_ball=X_ball, X_ball_cln=X_ball_cln,
                        names_free=np.array(nf), names_ball=np.array(nb))
    log(f"features saved; peak RSS {peak_rss_mb():.0f} MB")


# ----------------------------------------------------------------------------- stage fit
def stage_fit():
    path = os.path.join(OUT, "bar_probs.npz")
    if os.path.exists(path):
        log("fit: cached, skip")
        return
    F = np.load(os.path.join(OUT, "bar_feat.npz"))
    S = stack_blocks([train_rows(g) for g in GIDS])
    log(f"DFL all-7 training rows: free {len(S['yf'])}, ball {len(S['yb'])}, away prior {S['prior']:.3f}")
    p_free = mean_proba(F["X_free"], S["Xf"], S["yf"])
    p_ball = mean_proba(F["X_ball_cln"], S["Xb"], S["yb"])
    np.savez_compressed(path, p_free_real=p_free, p_ball_real=p_ball, prior_tr=np.float64(S["prior"]))
    log(f"fit: predictions saved; peak RSS {peak_rss_mb():.0f} MB")


# ----------------------------------------------------------------------------- stage shift
def dist_row(name, x):
    x = x[np.isfinite(x)]
    q = np.percentile(x, [5, 25, 50, 75, 95])
    return dict(metric=name, mean=float(x.mean()), p5=q[0], p25=q[1], p50=q[2], p75=q[3], p95=q[4], n=len(x))


def stage_shift(m):
    F = np.load(os.path.join(OUT, "bar_feat.npz"))
    B = np.load(os.path.join(OUT, "bar_probs.npz"))
    zc = np.load(os.path.join(EXP055, "bar_clean_probs.npz"))
    win = window_mask(len(m["play"]))
    play, bv = m["play"], m["bv"]
    keep = ~win
    rows = []

    # emissions: real vs v6 (ball: 0.5 base + 0.5 clean_mid, free: 9-family v6 P_free)
    mb = play & bv & keep
    p6_ball = ms._sigmoid(0.5 * ms._logit(zc["p_ball_base"]) + 0.5 * ms._logit(zc["p_ball_cmid"]))
    pr_b = B["p_ball_real"]
    rows += [dist_row("P_ball_real | visible", pr_b[mb]), dist_row("P_ball_v6 | visible", p6_ball[mb])]
    dis = np.mean((pr_b[mb] > 0.5) != (p6_ball[mb] > 0.5))
    rows.append(dict(metric="P_ball share disagree (>0.5 sides) | visible", mean=float(dis), n=int(mb.sum())))
    rows.append(dict(metric="P_ball pearson | visible", mean=float(np.corrcoef(pr_b[mb], p6_ball[mb])[0, 1]),
                     n=int(mb.sum())))
    rows.append(dict(metric="P_ball spearman | visible", mean=float(spearmanr(pr_b[mb], p6_ball[mb])[0]),
                     n=int(mb.sum())))

    mf = play & keep
    pf6 = m["p_free"]
    pr_f = B["p_free_real"]
    rows += [dist_row("P_free_real | play", pr_f[mf]), dist_row("P_free_v6 | play", pf6[mf])]
    rows.append(dict(metric="P_free share disagree (>0.5 sides) | play",
                     mean=float(np.mean((pr_f[mf] > 0.5) != (pf6[mf] > 0.5))), n=int(mf.sum())))
    rows.append(dict(metric="P_free pearson | play", mean=float(np.corrcoef(pr_f[mf], pf6[mf])[0, 1]), n=int(mf.sum())))
    rows.append(dict(metric="P_free spearman | play", mean=float(spearmanr(pr_f[mf], pf6[mf])[0]), n=int(mf.sum())))

    # permutation importance: fit on 6 DFL matches, score on the held-out one (AUC, alive frames)
    held = GIDS[0]
    S_h = stack_blocks([train_rows(g) for g in GIDS if g != held])
    ev = train_rows(held)
    S_all = stack_blocks([train_rows(g) for g in GIDS])
    names_free = [str(x) for x in F["names_free"]]
    names_ball = [str(x) for x in F["names_ball"]]
    top = {}
    for kind, Xtr, ytr, Xev, yev, names, Xbar, mask_bar in (
            ("free", S_h["Xf"], S_h["yf"], ev["Xf"], ev["yf"], names_free, F["X_free"], mf),
            ("ball", S_h["Xb"], S_h["yb"], ev["Xb"], ev["yb"], names_ball, F["X_ball_cln"], mb)):
        clf = HistGradientBoostingClassifier(max_iter=200, random_state=0).fit(Xtr, ytr)
        sub = np.arange(0, len(yev), 2)
        pi = permutation_importance(clf, Xev[sub], yev[sub], scoring="roc_auc", n_repeats=3, random_state=0)
        order = np.argsort(-pi.importances_mean)[:10]
        dfl_pool = S_all["Xf"] if kind == "free" else S_all["Xb"]
        for rank, j in enumerate(order):
            a, b = dfl_pool[:, j], Xbar[mask_bar, j]
            a, b = a[np.isfinite(a)], b[np.isfinite(b)]
            pooled = np.sqrt((a.var() + b.var()) / 2) + 1e-12
            top.setdefault(kind, []).append(dict(
                model=f"P_{kind}_real", rank=rank + 1, feature=names[j],
                perm_auc_drop=float(pi.importances_mean[j]), smd_dfl_minus_bar=float((a.mean() - b.mean()) / pooled),
                dfl_mean=float(a.mean()), bar_mean=float(b.mean()), n_bar_frames=int(len(b))))
        log(f"permutation importance {kind}: top-10 mean AUC drop {pi.importances_mean[order].mean():.4f}")
        del clf, pi
    pd.DataFrame(top["free"] + top["ball"]).to_csv(os.path.join(OUT, "top10_smd.csv"), index=False)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "domain_shift.csv"), index=False)
    print("\n--- emission domain shift (BAR-ATH, public window excluded) ---", flush=True)
    print(pd.DataFrame(rows).round(4).to_string(index=False), flush=True)
    print("\n--- top-10 features per model (permutation AUC drop on held-out DFL match; SMD DFL-BAR) ---",
          flush=True)
    print(pd.DataFrame(top["free"] + top["ball"]).round(3).to_string(index=False), flush=True)
    log(f"shift done; peak RSS {peak_rss_mb():.0f} MB")


# ----------------------------------------------------------------------------- stage decode
def nw_metrics(pred, ref, play, win, periods):
    """Aggregates over play frames outside the public window only."""
    r = play & ~win
    minutes = r.sum() / FPS / 60
    f = pm.fill_abstentions(pred.copy(), periods)
    spells = pm.possession_spells(f, periods)
    kept = [s for s in spells if not win[(s[0] + s[1]) // 2]]
    teams = [s[2] for s in kept]
    switches = sum(1 for i in range(len(kept) - 1) if teams[i] != teams[i + 1])
    return dict(poss_pm=len(kept) / minutes, pctD=float(np.mean(pred[r] == pm.D)),
                switches_pm=switches / minutes, changed_vs_v6=float(np.mean(pred[r] != ref[r])))


def variant_inputs(m, zc, zd, B):
    """(p_vis, p_free, p_dead, prior, temp) per variant. v6 reproduces make_submission v6 (exp-055 row 5e)."""
    pf6 = m["p_free"]
    lb6 = 0.5 * ms._logit(zc["p_ball_base"]) + 0.5 * ms._logit(zc["p_ball_cmid"])
    prior6 = float(zc["prior_base"])
    pdw8 = zd["real_w8"].astype(np.float64)
    lpb, lpf = ms._logit(B["p_ball_real"]), ms._logit(B["p_free_real"])
    prior_tr = float(B["prior_tr"])
    lp = ms._logit(np.float64(prior_tr))
    lf6 = ms._logit(pf6)
    pfr = B["p_free_real"]
    return {
        "v6": (ms._sigmoid(lb6 + lf6 - ms._logit(np.float64(prior6))), pf6, pdw8, prior6, V6_TEMP),
        "R_ball": (ms._sigmoid(lpb + lf6 - lp), pf6, pdw8, prior_tr, V6_TEMP),
        "R_free": (ms._sigmoid(lb6 + ms._logit(pfr) - lp), pfr, pdw8, prior_tr, V6_TEMP),
        "R_both": (ms._sigmoid(lpb + ms._logit(pfr) - lp), pfr, pdw8, prior_tr, V6_TEMP),
        "R_both_blend": (ms._sigmoid(0.5 * lpb + 0.5 * lb6 + ms._logit(pfr) - lp), pfr, pdw8, prior_tr, V6_TEMP),
    }, prior_tr


def stage_decode(m):
    zc = np.load(os.path.join(EXP055, "bar_clean_probs.npz"))
    zd = np.load(os.path.join(EXP055, "pdead_bar.npz"))
    B = np.load(os.path.join(OUT, "bar_probs.npz"))
    periods = m["periods"]
    play, bv = m["play"], m["bv"]
    win = window_mask(len(play))
    V, prior_tr = variant_inputs(m, zc, zd, B)
    log(f"DFL training prior (away share, alive frames) {prior_tr:.3f}; v6 pseudo prior {float(zc['prior_base']):.3f}")

    # reproduction check of v6 against the written submission (labels only, aggregates)
    pred_v6 = rvlib.decode(m, bv, p_vis=V["v6"][0], p_free=V["v6"][1], p_dead=V["v6"][2], prior=V["v6"][3],
                           temp=V["v6"][4])
    sub = rvlib.read_submission("submission_v6")
    diff_all = int(np.sum(pred_v6 != sub))
    diff_nw = int(np.sum((pred_v6 != sub) & ~win))
    log(f"v6 reproduction vs submission_v6: differing frames {diff_all} (outside public window {diff_nw})")

    # v4 baseline (the exp-055 guard reference), then the variants
    v4_args = dict(p_vis=m["p_vis"], p_free=m["p_free"], p_dead=zd["v4"], prior=float(m["prior"]), temp=V4_TEMP)
    preds = {"v4_baseline": rvlib.decode(m, bv, **v4_args), "v6": pred_v6}
    args = {"v4_baseline": v4_args}
    args.update({k: dict(p_vis=v[0], p_free=v[1], p_dead=v[2], prior=v[3], temp=v[4]) for k, v in V.items()})
    for k in V:
        if k != "v6":
            preds[k] = rvlib.decode(m, bv, **args[k])
    rows = []
    for k, p in preds.items():
        row = dict(variant=k, **nw_metrics(p, pred_v6, play, win, periods))
        rows.append(row)
        np.savez_compressed(os.path.join(OUT, f"pred_{k}.npz"), pred=p.astype(np.int8))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "decode_table.csv"), index=False)
    print("\n--- decode, public window excluded (ref = v6) ---", flush=True)
    print(df.round(4).to_string(index=False), flush=True)
    log(f"decode done; peak RSS {peak_rss_mb():.0f} MB")
    return args


# ----------------------------------------------------------------------------- stage guard
def stage_guard(m, args):
    tr = featlib.load_tracking()
    hz = rv2.gap_hazard(m, tr)
    del tr
    bv, play = m["bv"], m["play"]
    lengths = np.array([b - a for a, b in rv2.episodes(~bv & play) if b - a >= FPS])
    graded = rv2.graded_mask(len(bv)) & play
    starts = rv2.block_starts(rv2.GRADED)
    assert starts[0] == featlib.LO and starts[0] + rv2.BLOCK == featlib.HI, "block 0 must be the public window"
    rv2.HIDE_FRAC = 0.5
    masks = [rv2.make_mask(m, hz, lengths, np.random.default_rng(s)) for s in rv2.SEEDS]
    blk = {}
    for name, ov in args.items():
        pred = rvlib.decode(m, bv, **ov)
        acc = np.zeros(len(starts))
        for vis_m in masks:
            pr_m = rvlib.decode(m, vis_m, **ov)
            acc += np.array(rv2.block_scores(pred, pr_m, starts, graded)) / len(masks)
        blk[name] = acc
        log(f"guard {name}: done")
    keep = slice(1, None)  # drop block 0 = public window
    ref4 = blk["v4_baseline"][keep]
    ref6 = blk["v6"][keep]
    rows = []
    for name in blk:
        b = blk[name][keep]
        rows.append(dict(variant=name, guard_med=float(np.median(b)), guard_mean=float(np.mean(b)),
                         guard_d_v4_med=float(np.median(b - ref4)), guard_d_v6_med=float(np.median(b - ref6)),
                         n_blocks=len(b)))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "guard_table.csv"), index=False)
    dec = pd.read_csv(os.path.join(OUT, "decode_table.csv"))
    summ = dec.merge(df, on="variant", how="outer")
    summ.to_csv(os.path.join(OUT, "summary.csv"), index=False)
    print("\n--- RV2 guard (realistic, 50% hidden, 5 seeds; 19 blocks, public-window block dropped) ---", flush=True)
    print(df.round(4).to_string(index=False), flush=True)
    log(f"guard done; peak RSS {peak_rss_mb():.0f} MB")


def main(argv):
    os.makedirs(OUT, exist_ok=True)
    stages = argv or ["features", "fit", "shift", "decode", "guard"]
    m = rvlib.load_build("v4")  # cached build (no rebuild), periods/bv/play/p_free/p_vis/prior/ball_out
    log(f"v4 cache loaded; periods {m['periods']}; peak RSS {peak_rss_mb():.0f} MB")
    args = None
    for st in stages:
        if st == "features":
            wait_for_memory()
            stage_features(m)
        elif st == "fit":
            wait_for_memory()
            stage_fit()
        elif st == "shift":
            wait_for_memory()
            stage_shift(m)
        elif st == "decode":
            wait_for_memory()
            args = stage_decode(m)
        elif st == "guard":
            wait_for_memory()
            if args is None:
                zc = np.load(os.path.join(EXP055, "bar_clean_probs.npz"))
                zd = np.load(os.path.join(EXP055, "pdead_bar.npz"))
                B = np.load(os.path.join(OUT, "bar_probs.npz"))
                V, _ = variant_inputs(m, zc, zd, B)
                args = {"v4_baseline": dict(p_vis=m["p_vis"], p_free=m["p_free"], p_dead=zd["v4"],
                                            prior=float(m["prior"]), temp=V4_TEMP)}
                args.update({k: dict(p_vis=v[0], p_free=v[1], p_dead=v[2], prior=v[3], temp=v[4])
                             for k, v in V.items()})
            stage_guard(m, args)
        else:
            raise SystemExit(f"unknown stage {st}")
    log(f"all stages done; peak RSS {peak_rss_mb():.0f} MB")


if __name__ == "__main__":
    main(sys.argv[1:])
