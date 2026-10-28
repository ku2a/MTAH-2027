"""exp-033: P(dead) bias when only 16-18 players are visible (idea D-T8).

Evaluates count-robust features (D8_norm), explicit player count feature (D8_count),
their combination (D8_both), and tracker-dropout augmentation (D8_drop).

Measures:
  1. Metrica LOGO: frame AUC, stoppage precision/recall and boundary errors on clean and truncated test copies.
  2. Our match: P(dead) on surely-alive frames by visible player bins (<=16, 17-18, 19-20, 21-22) and all play frames.
  3. Gap-injection harness (v4 first as reference) and full-match no-GT sanity.
"""
import argparse
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "scripts", "explore"))
sys.path.insert(0, os.path.join(ROOT, "src"))

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from common import pm, atd
import featlib
from hmmlib import Ctx, FPS
import make_submission as ms
from metrica_lib import load_game, PITCH
from deadlib import (
    dedupe,
    truncate_like,
    extend_only,
    sg_velocity,
    context_features,
    WINDOWS_S,
)
from hmm3 import dead_only, episode_scores, viterbi3, D

OUT_DIR = os.path.join(ROOT, "out", "explore", "exp033")
V4_CACHE = os.path.join(ROOT, "out", "explore", "exp032", "v4_cache.npz")
os.makedirs(OUT_DIR, exist_ok=True)

PRIOR_D = 0.352
D_PARAMS = dict(temp_d=0.3, min_dead_s=4.0, stops_per_min=1.0, mean_dead_s=15.0, bias=-0.5)


# -----------------------------------------------------------------------------
# Base signals: v4 baseline vs count-normalized
# -----------------------------------------------------------------------------
def base_signals_v4(xy, team, pitch):
    """Original signals from deadlib.py."""
    L, W = float(pitch[0]), float(pitch[1])
    v = sg_velocity(xy)
    sp = np.hypot(v[..., 0], v[..., 1])
    ok = np.isfinite(sp)
    n = np.maximum(ok.sum(1), 1)

    def frac(m):
        return np.where(ok.sum(1) > 0, (m & ok).sum(1) / n, np.nan)

    with np.errstate(invalid="ignore"):
        tm = np.stack([np.nanmean(np.where(team[None] == k, sp, np.nan), 1) for k in (0, 1)], 1)
        mov = ok & (sp > 1.0)
        ang = np.arctan2(v[..., 1], v[..., 0])
        kur = np.abs(np.nansum(np.where(mov, np.exp(1j * ang), 0), 1)) / np.maximum(mov.sum(1), 1)
        kur[mov.sum(1) < 4] = np.nan
        x, y = xy[..., 0], xy[..., 1]
        box = lambda x0, x1: ((x >= x0) & (x <= x1) & (np.abs(y - W / 2) <= 20.16)).sum(1)
        sig = dict(
            sp_mean=np.nanmean(sp, 1), sp_med=np.nanmedian(sp, 1), sp_p90=np.nanpercentile(sp, 90, 1),
            f_lt05=frac(sp < 0.5), f_lt1=frac(sp < 1.0), f_gt2=frac(sp > 2.0), f_gt4=frac(sp > 4.0),
            team_slow=np.nanmin(tm, 1), team_fast=np.nanmax(tm, 1), kuramoto=kur,
            std_x=np.nanstd(x, 1), std_y=np.nanstd(y, 1),
            cx_off=np.abs(np.nanmean(x, 1) - L / 2), cy_off=np.abs(np.nanmean(y, 1) - W / 2),
            in_box=np.maximum(box(0, 16.5), box(L - 16.5, L)).astype(np.float32),
            near_touch=((y < 3) | (y > W - 3)).sum(1).astype(np.float32),
            near_goalline=((x < 3) | (x > L - 3)).sum(1).astype(np.float32),
        )
    return pd.DataFrame(sig)


def base_signals_norm(xy, team, pitch):
    """Count-robust signals: in_box, near_touch, near_goalline normalized by visible count."""
    L, W = float(pitch[0]), float(pitch[1])
    v = sg_velocity(xy)
    sp = np.hypot(v[..., 0], v[..., 1])
    ok = np.isfinite(sp)
    n = np.maximum(ok.sum(1), 1)

    def frac(m):
        return np.where(ok.sum(1) > 0, (m & ok).sum(1) / n, np.nan)

    with np.errstate(invalid="ignore"):
        tm = np.stack([np.nanmean(np.where(team[None] == k, sp, np.nan), 1) for k in (0, 1)], 1)
        mov = ok & (sp > 1.0)
        ang = np.arctan2(v[..., 1], v[..., 0])
        kur = np.abs(np.nansum(np.where(mov, np.exp(1j * ang), 0), 1)) / np.maximum(mov.sum(1), 1)
        kur[mov.sum(1) < 4] = np.nan
        x, y = xy[..., 0], xy[..., 1]
        box = lambda x0, x1: ((x >= x0) & (x <= x1) & (np.abs(y - W / 2) <= 20.16) & ok).sum(1)
        sig = dict(
            sp_mean=np.nanmean(sp, 1), sp_med=np.nanmedian(sp, 1), sp_p90=np.nanpercentile(sp, 90, 1),
            f_lt05=frac(sp < 0.5), f_lt1=frac(sp < 1.0), f_gt2=frac(sp > 2.0), f_gt4=frac(sp > 4.0),
            team_slow=np.nanmin(tm, 1), team_fast=np.nanmax(tm, 1), kuramoto=kur,
            std_x=np.nanstd(x, 1), std_y=np.nanstd(y, 1),
            cx_off=np.abs(np.nanmean(x, 1) - L / 2), cy_off=np.abs(np.nanmean(y, 1) - W / 2),
            # Count features replaced by per-visible-player fractions
            in_box=(np.where(ok.sum(1) > 0, np.maximum(box(0, 16.5), box(L - 16.5, L)) / n, np.nan)).astype(np.float32),
            near_touch=frac((y < 3) | (y > W - 3)).astype(np.float32),
            near_goalline=frac((x < 3) | (x > L - 3)).astype(np.float32),
        )
    return pd.DataFrame(sig)


def visible_count_col(xy):
    """(N, 1) float32 column of visible player count."""
    return np.isfinite(xy[..., 0]).sum(1, keepdims=True).astype(np.float32)


def truncate_like_drop(xy, counts, block=250, rng=None, max_drop=3):
    """Camera truncation + extra uniform random dropout of 0-3 players."""
    rng = np.random.default_rng(0) if rng is None else rng
    xy = xy.copy()
    n = len(xy)
    for s in range(0, n, block):
        k = int(rng.choice(counts))
        seg = xy[s:s + block]
        cx = np.nanmean(seg[..., 0])
        dist = np.abs(np.nanmean(seg[..., 0], 0) - cx)
        on = np.flatnonzero(np.isfinite(dist))
        if len(on) > k:
            drop = on[np.argsort(dist[on])[k:]]
            seg[:, drop] = np.nan
        # Extra dropout of 0-3 players uniformly
        if max_drop > 0:
            remaining = np.flatnonzero(np.isfinite(np.nanmean(seg[..., 0], 0)))
            n_extra = int(rng.integers(0, max_drop + 1))
            if len(remaining) > n_extra and n_extra > 0:
                extra_drop = rng.choice(remaining, size=n_extra, replace=False)
                seg[:, extra_drop] = np.nan
    return xy


# -----------------------------------------------------------------------------
# Caching features for Metrica & our match
# -----------------------------------------------------------------------------
def get_cached_features(name, xy, team, pitch, func_base):
    cache_path = os.path.join(OUT_DIR, f"feat_{name}.npz")
    if os.path.exists(cache_path):
        z = np.load(cache_path)
        return z["X"]
    sig = func_base(xy, team, pitch)
    ctx_df = context_features(sig)
    X = ctx_df.values.astype(np.float32)
    np.savez_compressed(cache_path, X=X)
    return X


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rebuild-v4", action="store_true", help="Force rebuild v4 baseline cache")
    args = parser.parse_args()

    print("=== exp-033: P(dead) bias with 16-18 visible players (idea D-T8) ===", flush=True)

    # 1. Load or build v4 and baseline reproduction check (Rule 5)
    print("\n--- Baseline Check (Rule 5) ---", flush=True)
    if os.path.exists(V4_CACHE) and not args.rebuild_v4:
        print(f"Loading v4 cache from {V4_CACHE}...", flush=True)
        c = np.load(V4_CACHE)
        periods = [tuple(int(x) for x in p) for p in c["periods"]]
        featlib.PLAY = periods
        featlib.HALVES = periods
        ctx = Ctx()
        m = dict(
            tr=ctx.tr,
            ctx=ctx,
            periods=periods,
            p_both=c["p_both"],
            p_free=c["p_free"],
            p_vis=c["p_vis"],
            temp=float(c["temp"]),
            p_dead=c["p_dead"],
            ball_out=c["ball_out"],
        )
    else:
        print("Building v4 via ms.build('v4')...", flush=True)
        m = ms.build("v4")
        ctx = m["ctx"]

    v4_pred = ms.decode(m, ctx.bv)
    sub_v4_path = os.path.join(ROOT, "out", "submission", "submission_v4.csv")
    v4_csv = pm.label_codes(pm.read_label_csv(sub_v4_path))
    v4_match = bool(np.array_equal(v4_pred, v4_csv))
    print(f"v4 reproduction check: {v4_match}", flush=True)
    if not v4_match:
        raise RuntimeError("Rule 5 baseline check failed! decode(m, ctx.bv) != submission_v4.csv")

    tr = ctx.tr
    play = ctx.play
    team_our = tr.equipo.astype(np.int8)
    xy_dedup = dedupe(tr.metros(tr.xy), team_our)
    counts = np.isfinite(tr.xy[..., 0]).sum(1)[play]

    # Pre-extract Metrica games
    print("\nLoading Metrica games 1-3...", flush=True)
    games = {gid: load_game(gid) for gid in (1, 2, 3)}

    # Build clean and truncated versions for Metrica
    print("Building / loading feature sets for Metrica and our match...", flush=True)
    F_v4_clean = {gid: get_cached_features(f"metrica_g{gid}_v4_clean", games[gid].xy, games[gid].team, PITCH, base_signals_v4) for gid in games}
    F_norm_clean = {gid: get_cached_features(f"metrica_g{gid}_norm_clean", games[gid].xy, games[gid].team, PITCH, base_signals_norm) for gid in games}

    xy_trunc = {gid: truncate_like(games[gid].xy, counts, rng=np.random.default_rng(gid)) for gid in games}
    F_v4_trunc = {gid: get_cached_features(f"metrica_g{gid}_v4_trunc", xy_trunc[gid], games[gid].team, PITCH, base_signals_v4) for gid in games}
    F_norm_trunc = {gid: get_cached_features(f"metrica_g{gid}_norm_trunc", xy_trunc[gid], games[gid].team, PITCH, base_signals_norm) for gid in games}

    xy_drop = {gid: truncate_like_drop(games[gid].xy, counts, rng=np.random.default_rng(gid)) for gid in games}
    F_v4_drop = {gid: get_cached_features(f"metrica_g{gid}_v4_drop", xy_drop[gid], games[gid].team, PITCH, base_signals_v4) for gid in games}
    F_norm_drop = {gid: get_cached_features(f"metrica_g{gid}_norm_drop", xy_drop[gid], games[gid].team, PITCH, base_signals_norm) for gid in games}

    # Our match features
    F_our_v4 = get_cached_features("our_match_v4", xy_dedup, team_our, atd.CAMPO, base_signals_v4)
    F_our_norm = get_cached_features("our_match_norm", xy_dedup, team_our, atd.CAMPO, base_signals_norm)

    n_our = visible_count_col(xy_dedup)
    n_met_clean = {gid: visible_count_col(games[gid].xy) for gid in games}
    n_met_trunc = {gid: visible_count_col(xy_trunc[gid]) for gid in games}
    n_met_drop = {gid: visible_count_col(xy_drop[gid]) for gid in games}

    # Helper to construct variant features:
    # variant -> (X_clean_dict, X_trunc_dict, X_our)
    def assemble_features(var_name):
        if var_name == "v4":
            return F_v4_clean, F_v4_trunc, F_our_v4
        elif var_name == "D8_norm":
            return F_norm_clean, F_norm_trunc, F_our_norm
        elif var_name == "D8_count":
            c_cl = {g: np.hstack([F_v4_clean[g], n_met_clean[g]]) for g in games}
            c_tr = {g: np.hstack([F_v4_trunc[g], n_met_trunc[g]]) for g in games}
            c_our = np.hstack([F_our_v4, n_our])
            return c_cl, c_tr, c_our
        elif var_name == "D8_both":
            b_cl = {g: np.hstack([F_norm_clean[g], n_met_clean[g]]) for g in games}
            b_tr = {g: np.hstack([F_norm_trunc[g], n_met_trunc[g]]) for g in games}
            b_our = np.hstack([F_our_norm, n_our])
            return b_cl, b_tr, b_our
        elif var_name == "D8_drop":
            return F_v4_clean, F_v4_drop, F_our_v4
        elif var_name == "D8_both_drop":
            bd_cl = {g: np.hstack([F_norm_clean[g], n_met_clean[g]]) for g in games}
            bd_tr = {g: np.hstack([F_norm_drop[g], n_met_drop[g]]) for g in games}
            bd_our = np.hstack([F_our_norm, n_our])
            return bd_cl, bd_tr, bd_our
        else:
            raise ValueError(f"Unknown variant {var_name}")

    VARIANTS = ["v4", "D8_norm", "D8_count", "D8_both", "D8_drop", "D8_both_drop"]

    # -----------------------------------------------------------------------------
    # Measure 1: Metrica LOGO Evaluation (clean & truncated test copies)
    # -----------------------------------------------------------------------------
    print("\n--- Measure 1: Metrica Leave-One-Game-Out Evaluation ---", flush=True)

    def segs(g):
        return [(int(np.flatnonzero(g.period == k)[0]), int(np.flatnonzero(g.period == k)[-1]) + 1) for k in (1, 2)]

    def evaluate_game(g, p_dead):
        pl = g.period > 0
        auc = roc_auc_score(g.dead[pl], p_dead[pl])
        dm = np.zeros(len(g.period), bool)
        for a, b in segs(g):
            dm[a:b] = dead_only(p_dead[a:b], PRIOR_D, **D_PARAMS)
        es = episode_scores(g.dead, dm, pl)
        es["auc"] = auc
        return es

    metrica_results = {}
    for var in VARIANTS:
        t0 = time.time()
        X_cl, X_tr, _ = assemble_features(var)
        res_clean = []
        res_trunc = []
        for gid in (1, 2, 3):
            trn = [k for k in (1, 2, 3) if k != gid]
            X_train = np.concatenate([S[k][games[k].period > 0][::5] for k in trn for S in (X_cl, X_tr)])
            y_train = np.concatenate([games[k].dead[games[k].period > 0][::5] for k in trn for S in (X_cl, X_tr)])
            clf = HistGradientBoostingClassifier(max_iter=300, random_state=0).fit(X_train, y_train)

            # Test clean
            pl_te = games[gid].period > 0
            p_te_c = np.full(len(games[gid].period), np.nan, np.float32)
            p_te_c[pl_te] = clf.predict_proba(X_cl[gid][pl_te])[:, 1]
            res_clean.append(evaluate_game(games[gid], p_te_c))

            # Test truncated
            p_te_t = np.full(len(games[gid].period), np.nan, np.float32)
            p_te_t[pl_te] = clf.predict_proba(X_tr[gid][pl_te])[:, 1]
            res_trunc.append(evaluate_game(games[gid], p_te_t))

        # Averages across 3 games
        def avg_res(res_list):
            return {
                "auc": np.mean([r["auc"] for r in res_list]),
                "prec": np.mean([r["prec"] for r in res_list]),
                "rec": np.mean([r["rec"] for r in res_list]),
                "f1": np.mean([r["f1"] for r in res_list]),
                "start_err": np.median([r["start_err"] for r in res_list]),
                "end_err": np.median([r["end_err"] for r in res_list]),
            }

        metrica_results[var] = {
            "clean": avg_res(res_clean),
            "trunc": avg_res(res_trunc),
        }
        print(f"Metrica LOGO {var:<12} (elapsed {time.time()-t0:.1f}s): "
              f"Clean AUC {metrica_results[var]['clean']['auc']:.3f} (P/R {metrica_results[var]['clean']['prec']:.2f}/{metrica_results[var]['clean']['rec']:.2f}, F1 {metrica_results[var]['clean']['f1']:.3f}) | "
              f"Trunc AUC {metrica_results[var]['trunc']['auc']:.3f} (P/R {metrica_results[var]['trunc']['prec']:.2f}/{metrica_results[var]['trunc']['rec']:.2f}, F1 {metrica_results[var]['trunc']['f1']:.3f})",
              flush=True)

    print("\n--- Metrica LOGO Detailed Table ---")
    print(f"{'variant':<14} | {'Clean AUC':>9} {'Clean P':>7} {'Clean R':>7} {'Clean F1':>8} {'err_s':>6} {'err_e':>6} | {'Trunc AUC':>9} {'Trunc P':>7} {'Trunc R':>7} {'Trunc F1':>8} {'err_s':>6} {'err_e':>6}")
    for var in VARIANTS:
        c = metrica_results[var]["clean"]
        t = metrica_results[var]["trunc"]
        print(f"{var:<14} | {c['auc']:9.3f} {c['prec']:7.3f} {c['rec']:7.3f} {c['f1']:8.3f} {c['start_err']:6.1f} {c['end_err']:6.1f} | "
              f"{t['auc']:9.3f} {t['prec']:7.3f} {t['rec']:7.3f} {t['f1']:8.3f} {t['start_err']:6.1f} {t['end_err']:6.1f}")

    # -----------------------------------------------------------------------------
    # Full Model Fitting & P(dead) on our match
    # -----------------------------------------------------------------------------
    print("\n--- Training Full Models on All 3 Metrica Games ---", flush=True)
    p_dead_dict = {"v4": m["p_dead"]}  # v4 is cached
    for var in VARIANTS:
        if var == "v4":
            continue
        t0 = time.time()
        X_cl, X_tr, X_our = assemble_features(var)
        X_full = np.concatenate([S[k][games[k].period > 0][::5] for k in (1, 2, 3) for S in (X_cl, X_tr)])
        y_full = np.concatenate([games[k].dead[games[k].period > 0][::5] for k in (1, 2, 3) for S in (X_cl, X_tr)])
        clf_full = HistGradientBoostingClassifier(max_iter=300, random_state=0).fit(X_full, y_full)
        p_d = clf_full.predict_proba(X_our)[:, 1]
        p_dead_dict[var] = p_d
        print(f"Trained full model {var:<12} in {time.time()-t0:.1f}s. P(dead) mean on play: {p_d[play].mean():.3f}", flush=True)

    # -----------------------------------------------------------------------------
    # Measure 2: Our Match Task-Specific Diagnostics (Bias on surely-alive frames)
    # -----------------------------------------------------------------------------
    print("\n--- Measure 2: Our Match P(dead) Bias by Visible Players ---", flush=True)
    bm = tr.metros(tr.balon)
    bmm = np.where(np.isfinite(bm), bm, np.nan)
    bspd = pd.Series(np.hypot(*np.gradient(bmm, axis=0).T) * FPS).rolling(5, center=True, min_periods=1).median().values
    alive_sure = play & ctx.bv & (bspd > 8) & (bspd < 40)
    n_vis = np.isfinite(xy_dedup[..., 0]).sum(1)

    BINS = [
        ("<=16", (n_vis <= 16)),
        ("17-18", (n_vis >= 17) & (n_vis <= 18)),
        ("19-20", (n_vis >= 19) & (n_vis <= 20)),
        ("21-22", (n_vis >= 21) & (n_vis <= 22)),
    ]

    print("Counts of surely-alive frames by bin:")
    for bname, bmask in BINS:
        print(f"  bin {bname:<6}: {np.sum(alive_sure & bmask):>5} frames")

    print(f"\n{'variant':<14} | {'<=16':>7} {'17-18':>7} {'19-20':>7} {'21-22':>7} | {'ratio 17-18 / 21-22':>20} | {'all play mean':>13}")
    bias_table = {}
    for var in VARIANTS:
        p_d = p_dead_dict[var]
        row = {}
        for bname, bmask in BINS:
            sub = alive_sure & bmask
            row[bname] = float(np.mean(p_d[sub])) if np.sum(sub) > 0 else np.nan
        ratio = row["17-18"] / row["21-22"] if row["21-22"] > 0 else np.nan
        row["ratio"] = ratio
        row["all_play"] = float(np.mean(p_d[play]))
        bias_table[var] = row
        print(f"{var:<14} | {row['<=16']:7.3f} {row['17-18']:7.3f} {row['19-20']:7.3f} {row['21-22']:7.3f} | {ratio:20.2f}x | {row['all_play']:13.3f}")

    # -----------------------------------------------------------------------------
    # Measure 3: Gap-Injection Harness & Full-Match Sanity
    # -----------------------------------------------------------------------------
    print("\n--- Measure 3: Gap-Injection Harness (v4 first as reference) ---", flush=True)
    harness_variants = {}
    for var in VARIANTS:
        m_var = dict(m, p_dead=p_dead_dict[var])
        harness_variants[var] = (lambda m_copy: (lambda v: ms.decode(m_copy, v)))(m_var)

    harness_res = ctx.harness(harness_variants, ref="v4")

    print("\n--- Full-Match No-GT Sanity (real ball) ---", flush=True)
    minutes = sum(b - a for a, b in m["periods"]) / FPS / 60
    print(f"{'variant':<14} {'poss/min':>8} {'D share':>8} {'H share':>8} {'n_D':>5} {'med D s':>8} {'diff_v4':>8} {'diff_%':>7}")

    sanity_results = {}
    for var, fn in harness_variants.items():
        pred = fn(ctx.bv)
        f = pm.fill_abstentions(pred.copy(), m["periods"])
        spells = pm.possession_spells(f, m["periods"])
        poss_min = len(spells) / minutes
        d_share = float(np.mean(pred[play] == 2))
        h_share = float(np.mean(pred[play] == 0))

        # D episodes inside periods
        segs_pred = pm.segments(pred, m["periods"])
        d_segs = [s for s in segs_pred if s[2] == 2]
        n_d = len(d_segs)
        d_lens = [(s[1] - s[0]) / FPS for s in d_segs]
        med_d = float(np.median(d_lens)) if d_lens else 0.0

        diff = pred[play] != v4_pred[play]
        n_diff = int(np.sum(diff))
        pct_diff = float(np.mean(diff) * 100.0)

        sanity_results[var] = dict(
            poss_min=poss_min,
            d_share=d_share,
            h_share=h_share,
            n_d=n_d,
            med_d=med_d,
            n_diff=n_diff,
            pct_diff=pct_diff,
        )
        print(f"{var:<14} {poss_min:8.2f} {d_share:8.3f} {h_share:8.3f} {n_d:5d} {med_d:8.1f} {n_diff:8d} {pct_diff:6.1f}%")

    # Save summary report to file
    summary_path = os.path.join(OUT_DIR, "summary.txt")
    with open(summary_path, "w") as fp:
        fp.write("=== exp-033 Summary Report ===\n\n")
        fp.write("--- Metrica LOGO ---\n")
        for var in VARIANTS:
            c = metrica_results[var]["clean"]
            t = metrica_results[var]["trunc"]
            fp.write(f"{var:<14} Clean AUC {c['auc']:.3f} P {c['prec']:.3f} R {c['rec']:.3f} F1 {c['f1']:.3f} | Trunc AUC {t['auc']:.3f} P {t['prec']:.3f} R {t['rec']:.3f} F1 {t['f1']:.3f}\n")
        fp.write("\n--- Bias Table (P(dead) on surely alive frames) ---\n")
        for var in VARIANTS:
            r = bias_table[var]
            fp.write(f"{var:<14} <=16: {r['<=16']:.3f}, 17-18: {r['17-18']:.3f}, 19-20: {r['19-20']:.3f}, 21-22: {r['21-22']:.3f}, play: {r['all_play']:.3f}\n")
        fp.write("\n--- Sanity Table ---\n")
        for var in VARIANTS:
            s = sanity_results[var]
            fp.write(f"{var:<14} poss/min {s['poss_min']:.2f}, D share {s['d_share']:.3f}, H share {s['h_share']:.3f}, n_D {s['n_d']}, med D {s['med_d']:.1f}s, diff {s['n_diff']} ({s['pct_diff']:.1f}%)\n")
    print(f"\nSaved summary to {summary_path}", flush=True)


if __name__ == "__main__":
    main()
