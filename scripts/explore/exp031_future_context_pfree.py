"""exp-031: Future context and camera motion in the ball-free team model (ideas T7 and T8).

Pipeline:
  1. Load or build v4 baseline, verify byte-identical reproduction of submission_v4.csv.
  2. Select top 30 ball-free features by pseudo-label AUC on train mask.
  3. Construct feature matrices:
     - T7_future: X_free + f(t+k), f(t+k)-f(t) for k in (25, 50, 75) frames (180 extra cols).
     - T7_pastfuture: T7_future + f(t-k), f(t-k)-f(t) for k in (25, 50) frames (120 extra cols).
     - T8_camera: X_free + oriented, smoothed cam_x, width, velocities, accelerations at t, t+25, t+50 (15 cols).
     - T7T8: T7_future + T8_camera columns.
  4. Train 5-seed OOF ensemble of 5-fold CV for each P_free variant, cache to out/explore/exp031/.
  5. Select team temperature for each variant matching 3.0 possessions/min (no GT).
  6. Evaluate:
     - Gap-injection harness (19 donors, paired Δ vs v4, W/L).
     - Full-match no-GT sanity (possessions/min, D share, H share, D episodes count & median length, diffs vs v4).
     - ctx.scores() for each P_free.
     - lag_probe replication (mean P(new team) at -1, 0, +0.5, +1, +2, +5 s around pseudo-label switches).
     - control_lag replication (switches decoded >1.5 s late and median lag, real ball and hidden ball).

Run from repo root:
    OMP_NUM_THREADS=4 uv run python scripts/explore/exp031_future_context_pfree.py
"""
import argparse
import gc
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "scripts", "explore"))
sys.path.insert(0, os.path.join(ROOT, "src"))

from common import LO, HI, pm  # noqa: E402
import featlib  # noqa: E402
import hmm3  # noqa: E402
from hmmlib import Ctx, FPS  # noqa: E402
import make_submission as ms  # noqa: E402
from make_submission import SEEDS  # noqa: E402
from mtah_2027 import atd  # noqa: E402

EXP_DIR = os.path.join(ROOT, "out", "explore", "exp031")
os.makedirs(EXP_DIR, exist_ok=True)


def shift_within_periods(X, k, periods):
    """Shift 2D array X of shape (N, D) by k frames (+k = future, -k = past).
    Values beyond period boundaries are NaN.
    """
    N, D = X.shape
    out = np.full((N, D), np.nan, dtype=np.float32)
    for a, b in periods:
        if k > 0:
            if b - a > k:
                out[a:b - k] = X[a + k:b]
        elif k < 0:
            shift = -k
            if b - a > shift:
                out[a + shift:b] = X[a:b - shift]
        else:
            out[a:b] = X[a:b]
    return out


def choose_temp(ctx, p_both, p_free_new, periods):
    """Re-choose team temperature with the same no-GT rule as ms.build()."""
    minutes = sum(b - a for a, b in periods) / FPS / 60

    def rate(t):
        f = pm.fill_abstentions(ctx.decode(ctx.bv, p_both, p_free_new, segs=periods, temp=t), periods)
        return len(pm.possession_spells(f, periods)) / minutes

    rates = {t: rate(t) for t in ms.TEMPS}
    best_t = min(ms.TEMPS, key=lambda t: abs(rates[t] - ms.POSS_PER_MIN))
    return best_t, rates[best_t], rates


def compute_lag_probe(p_free_dict, lab, FPS=25):
    """Replicate lag_probe.py event-triggered mean of P(new team)."""
    team, ball, play = lab["team"], lab["ball"], lab["play"]
    n = len(team)
    W = 10 * FPS
    ch = np.where((team[1:] != team[:-1]) & (team[1:] >= 0) & (team[:-1] >= 0))[0] + 1
    pub = np.zeros(n, bool)
    pub[LO - 1500:HI + 1500] = True
    keep = []
    for c in ch:
        a, b = c - W, c + W
        if a < 0 or b >= n or pub[a:b].any() or not play[a:b].all():
            continue
        if not (ball[c - 2 * FPS:c + 2 * FPS].mean() > 0.8):
            continue
        keep.append(c)
    keep = np.array(keep)

    t = (np.arange(2 * W) - W) / FPS
    results = {}
    for name, pf in p_free_dict.items():
        out = []
        for c in keep:
            seg = pf[c - W:c + W].copy()
            to_a = team[c] == 1
            out.append(seg if to_a else 1.0 - seg)
        allp = np.array(out)
        m_curve = np.nanmean(allp, 0)
        cross = t[np.argmax(m_curve > 0.5)] if (m_curve > 0.5).any() else np.nan
        cr = []
        for row in allp:
            idx = np.where((row > 0.5) & (t > -5))[0]
            cr.append(t[idx[0]] if len(idx) else np.nan)
        cr = np.array(cr)
        median_cr = np.nanmedian(cr)
        p25 = np.nanpercentile(cr, 25)
        p75 = np.nanpercentile(cr, 75)
        vals = {s: m_curve[int((s + 10) * FPS)] for s in (-1, 0, 0.5, 1, 2, 5)}
        results[name] = dict(cross=cross, median_cr=median_cr, p25=p25, p75=p75,
                             vals=vals, n_events=len(keep))
    return results


def compute_control_lag(m_dict, lab, tr, FPS=25):
    """Replicate control_lag.py: switches decoded >1.5s late and median lag.
    Evaluated with real ball and with ball hidden in +-5s around each change.
    """
    team, ball, play = lab["team"], lab["ball"], lab["play"]
    bm = tr.metros(tr.balon)
    speed = np.r_[0, np.linalg.norm(np.diff(bm, axis=0), axis=1) * FPS]
    n = len(team)
    pub = np.zeros(n, bool)
    pub[LO - 1500:HI + 1500] = True

    candidates = []
    for c in np.where((team[1:] != team[:-1]) & (team[1:] >= 0) & (team[:-1] >= 0))[0] + 1:
        ctrl = c - featlib.CTRL_FRAMES
        a, b = ctrl - 5 * FPS, ctrl + 10 * FPS
        if a < 0 or b >= n or pub[a:b].any() or not play[a:b].all() or ball[ctrl - FPS:ctrl + 2 * FPS].mean() < 0.9:
            continue
        candidates.append((c, ctrl, a, b))

    v4_pred = ms.decode(m_dict["v4"], lab["ball"])
    valid_events = []
    for c, ctrl, a, b in candidates:
        if (v4_pred[ctrl - 2 * FPS:ctrl] == 2).any() or (v4_pred[ctrl:ctrl + 3 * FPS] == 2).any():
            continue
        new = team[c]
        keep_new = np.mean(team[c:c + 5 * FPS] == new)
        if keep_new >= 0.8:
            valid_events.append((c, ctrl, a, b, new))

    vis_real = lab["ball"]
    vis_hidden = vis_real.copy()
    for c, ctrl, a, b, new in valid_events:
        h_start = max(0, ctrl - 5 * FPS)
        h_end = min(n, ctrl + 5 * FPS)
        vis_hidden[h_start:h_end] = False

    res_real, res_hidden = {}, {}
    for name, m_var in m_dict.items():
        pred_real = ms.decode(m_var, vis_real)
        pred_hid = ms.decode(m_var, vis_hidden)
        for mode, pred, res_target in [("real", pred_real, res_real), ("hidden", pred_hid, res_hidden)]:
            lags = []
            for c, ctrl, a, b, new in valid_events:
                hit = np.where(pred[a:b] == new)[0]
                first = a + hit[hit >= 0][0] if len(hit) else None
                if first is None:
                    lags.append(np.nan)
                else:
                    lag = (first - ctrl) / FPS
                    if pred[ctrl - 1] == new:
                        k = ctrl - 1
                        while k > a and pred[k - 1] == new:
                            k -= 1
                        lag = (k - ctrl) / FPS
                    lags.append(lag)
            lags = np.array(lags, dtype=float)
            never = np.isnan(lags)
            valid_lags = lags[~never]
            med_lag = np.median(valid_lags) if len(valid_lags) else np.nan
            p_gt_1_5 = np.mean(valid_lags > 1.5) if len(valid_lags) else np.nan
            res_target[name] = dict(n_events=len(valid_events), n_never=int(never.sum()),
                                    median_lag=med_lag, late_1_5_share=p_gt_1_5)
    return res_real, res_hidden, len(valid_events)


def get_v4_model():
    """Load cached v4 or build it once and cache."""
    v4_cache_path = os.path.join(EXP_DIR, "v4_cache.npz")
    if os.path.exists(v4_cache_path):
        print(f"Loading cached v4 model from {v4_cache_path}...")
        z = np.load(v4_cache_path)
        periods = [(int(p[0]), int(p[1])) for p in z["periods"]]
        featlib.PLAY = periods
        featlib.HALVES = periods
        ctx = Ctx()
        tr = ctx.tr
        m = dict(
            tr=tr,
            ctx=ctx,
            periods=periods,
            p_both=z["p_both"],
            p_free=z["p_free"],
            p_ball=z["p_ball"],
            p_vis=z["p_vis"],
            temp=float(z["temp"]),
            p_dead=z["p_dead"],
            ball_out=z["ball_out"],
        )
        return m

    print("Building v4 model (training baseline GBMs, takes ~20-30 min)...")
    captured = {}
    orig_scores = Ctx.scores

    def hook_scores(self, p, name):
        captured[name] = p.copy()
        return orig_scores(self, p, name)

    Ctx.scores = hook_scores
    try:
        m = ms.build("v4")
    finally:
        Ctx.scores = orig_scores

    p_ball = captured.get("ball-families-only model")
    if p_ball is None:
        raise RuntimeError("Failed to capture p_ball during ms.build('v4')!")
    m["p_ball"] = p_ball

    print(f"Caching v4 model to {v4_cache_path}...")
    np.savez_compressed(
        v4_cache_path,
        p_free=m["p_free"],
        p_both=m["p_both"],
        p_ball=m["p_ball"],
        p_vis=m["p_vis"],
        p_dead=m["p_dead"],
        ball_out=m["ball_out"],
        temp=m["temp"],
        periods=np.array(m["periods"]),
    )
    return m


def main():
    t0 = time.time()
    print("=" * 70)
    print("exp-031: Future context and camera motion in the ball-free team model")
    print("=" * 70)

    # 1. Load or build v4
    m_v4 = get_v4_model()
    ctx = m_v4["ctx"]
    tr = m_v4["tr"]
    periods = m_v4["periods"]

    # 2. Section 5: Mandatory baseline check
    csv_v4_path = os.path.join(ROOT, "out", "submission", "submission_v4.csv")
    csv_v4 = pm.label_codes(pm.read_label_csv(csv_v4_path))
    pred_v4 = ms.decode(m_v4, ctx.bv)
    v4_identical = bool(np.array_equal(pred_v4, csv_v4))
    print(f"\n[Baseline check] decode(v4, ctx.bv) identical to submission_v4.csv: {v4_identical}")
    if not v4_identical:
        print("FATAL: v4 reproduction check FAILED! STOPPING.")
        sys.exit(1)

    # 3. Load base X_free
    print("\nLoading FREE feature families...")
    X_free, names_free = featlib.load_families(ms.FREE)
    print(f"X_free shape: {X_free.shape}, {len(names_free)} columns")

    # 4. Top 30 features by pseudo-label AUC on train mask (NO GT)
    train_mask = ctx.lab["train"]
    y_train = ctx.lab["team"][train_mask]
    aucs = []
    for j in range(X_free.shape[1]):
        col = X_free[train_mask, j]
        ok = np.isfinite(col)
        if ok.sum() < 100 or len(np.unique(y_train[ok])) < 2:
            aucs.append(0.0)
        else:
            aucs.append(abs(roc_auc_score(y_train[ok], col[ok]) - 0.5))
    aucs = np.array(aucs)
    top30_idx = np.argsort(aucs)[::-1][:30]
    print(f"\nSelected top 30 ball-free features by |AUC - 0.5| on train mask (range: {aucs[top30_idx[-1]]:.3f} - {aucs[top30_idx[0]]:.3f}):")
    for rank, idx in enumerate(top30_idx[:10], 1):
        print(f"  {rank:>2}. {names_free[idx]:<35} |AUC-0.5| = {aucs[idx]:.3f}")
    print(f"  ... ({len(top30_idx)} total)")

    X_top30 = X_free[:, top30_idx]

    # 5. Build feature columns
    # T7 Future columns: f(t+k) and f(t+k)-f(t) for k in (25, 50, 75)
    print("\nConstructing T7 future columns...")
    fut_list = []
    for k in (25, 50, 75):
        f_k = shift_within_periods(X_top30, k, periods)
        d_k = f_k - X_top30
        fut_list.extend([f_k, d_k])
    T7_fut_extra = np.concatenate(fut_list, axis=1).astype(np.float32)
    print(f"T7 future extra columns shape: {T7_fut_extra.shape} (180 cols)")

    # T7 Past columns: f(t-k) and f(t-k)-f(t) for k in (25, 50)
    print("Constructing T7 past columns...")
    past_list = []
    for k in (-25, -50):
        f_k = shift_within_periods(X_top30, k, periods)
        d_k = f_k - X_top30
        past_list.extend([f_k, d_k])
    T7_past_extra = np.concatenate(past_list, axis=1).astype(np.float32)
    print(f"T7 past extra columns shape: {T7_past_extra.shape} (120 cols)")

    # T8 Camera columns: cam_x (oriented, smoothed), width (smoothed), velocities, accelerations
    print("Constructing T8 camera columns...")
    z_cam = np.load(os.path.join(featlib.OUT, "camera_ball.npz"))
    cx = z_cam["cam_x"]
    width = z_cam["width"]
    sign = featlib.attack_sign(tr)
    L = float(atd.CAMPO[0])
    cx_or = np.where(sign < 0, L - cx, cx).astype(np.float32)
    cx_sm = pd.Series(cx_or).rolling(13, center=True, min_periods=1).median().values.astype(np.float32)
    w_sm = pd.Series(width).rolling(13, center=True, min_periods=1).median().values.astype(np.float32)
    cx_v = (np.gradient(cx_sm) * float(FPS)).astype(np.float32)
    cx_a = (np.gradient(cx_v) * float(FPS)).astype(np.float32)
    w_v = (np.gradient(w_sm) * float(FPS)).astype(np.float32)
    cam_base = np.column_stack([cx_sm, cx_v, cx_a, w_sm, w_v])
    cam_fut25 = shift_within_periods(cam_base, 25, periods)
    cam_fut50 = shift_within_periods(cam_base, 50, periods)
    T8_cam_extra = np.concatenate([cam_base, cam_fut25, cam_fut50], axis=1).astype(np.float32)
    print(f"T8 camera extra columns shape: {T8_cam_extra.shape} (15 cols)")

    # 6. Train/Load OOF P_free for each variant
    variants_X = {
        "T7_future": lambda: np.concatenate([X_free, T7_fut_extra], axis=1).astype(np.float32),
        "T7_pastfuture": lambda: np.concatenate([X_free, T7_fut_extra, T7_past_extra], axis=1).astype(np.float32),
        "T8_camera": lambda: np.concatenate([X_free, T8_cam_extra], axis=1).astype(np.float32),
        "T7T8": lambda: np.concatenate([X_free, T7_fut_extra, T8_cam_extra], axis=1).astype(np.float32),
    }

    p_free_dict = {"v4": m_v4["p_free"]}
    for var_name, get_X in variants_X.items():
        cache_path = os.path.join(EXP_DIR, f"p_free_{var_name}.npy")
        if os.path.exists(cache_path):
            print(f"\nLoading cached P_free for {var_name} from {cache_path}...")
            p_free_dict[var_name] = np.load(cache_path)
        else:
            print(f"\nTraining 5-seed OOF ensemble for {var_name}...")
            X_var = get_X()
            print(f"  Feature matrix shape: {X_var.shape}")
            t_var0 = time.time()
            oof_seeds = [ctx.oof(X_var, seed=s) for s in SEEDS]
            p_free_var = np.mean(oof_seeds, axis=0).astype(np.float32)
            np.save(cache_path, p_free_var)
            p_free_dict[var_name] = p_free_var
            print(f"  Completed in {time.time() - t_var0:.1f}s, saved to {cache_path}")
            del X_var
            gc.collect()

    del X_free, T7_fut_extra, T7_past_extra, T8_cam_extra, X_top30
    gc.collect()

    # 7. Model quality scores (ctx.scores)
    print("\n" + "=" * 70)
    print("Model quality scores (pseudo-label AUC & acc, read-only GT acc)")
    print("=" * 70)
    for var_name, pf in p_free_dict.items():
        ctx.scores(pf, f"{var_name} P_free")

    # 8. Re-choose team temperature per variant
    print("\n" + "=" * 70)
    print("Team temperature selection (no GT, full match, closest to 3.0 poss/min)")
    print("=" * 70)
    temps_dict = {"v4": m_v4["temp"]}
    m_dict = {"v4": m_v4}

    for var_name in ("T7_future", "T7_pastfuture", "T8_camera", "T7T8"):
        pf = p_free_dict[var_name]
        best_t, rate_val, _ = choose_temp(ctx, m_v4["p_both"], pf, periods)
        temps_dict[var_name] = best_t
        p_vis_var = ms._sigmoid(ms._logit(m_v4["p_ball"]) + ms._logit(pf) - ms._logit(ctx.prior))
        m_dict[var_name] = dict(
            m_v4,
            p_free=pf,
            p_vis=p_vis_var,
            temp=best_t,
        )
        print(f"  {var_name:<16}: temp = {best_t:.2f} ({rate_val:.2f} poss/min on team-only decoder)")

    # 9. Gap-injection harness (with v4 first as reference)
    print("\n" + "=" * 70)
    print("Gap-injection harness (19 donors, paired Δ vs v4)")
    print("=" * 70)
    harness_variants = {name: (lambda vis, m_var=m_dict[name]: ms.decode(m_var, vis)) for name in m_dict}
    harness_res = ctx.harness(harness_variants, ref="v4")

    # 10. No-GT sanity on full match with real ball
    print("\n" + "=" * 70)
    print("Full-match no-GT sanity (real ball)")
    print("=" * 70)
    minutes = sum(b - a for a, b in periods) / FPS / 60
    play = ctx.play
    sanity_rows = []
    preds_dict = {}

    for name in m_dict:
        pred = harness_variants[name](ctx.bv)
        preds_dict[name] = pred
        f_pred = pm.fill_abstentions(pred.copy(), periods)
        spells = pm.possession_spells(f_pred, periods)
        poss_min = len(spells) / minutes
        d_share = np.mean(pred[play] == 2)
        h_share = np.mean(pred[play] == 0)
        # D episodes within play frames
        d_play = (pred == 2) & play
        eps = hmm3.episodes(d_play)
        n_d_eps = len(eps)
        med_d_len = np.median([(b - a) / FPS for a, b in eps]) if n_d_eps else np.nan
        # Diff vs v4
        diff_count = int(np.sum(pred != pred_v4))
        diff_pct = float(np.mean((pred != pred_v4)[play]) * 100.0)

        sanity_rows.append((name, poss_min, d_share, h_share, n_d_eps, med_d_len, diff_count, diff_pct))
        print(f"  {name:<16}: {poss_min:.2f} poss/min | D {d_share:.3f} | H {h_share:.3f} | "
              f"D eps: {n_d_eps} (median {med_d_len:.1f}s) | diff v4: {diff_count} ({diff_pct:.1f}% of play)")

    # 11. Timing probe: replicate lag_probe.py
    print("\n" + "=" * 70)
    print("Timing diagnostic: lag_probe replication (mean P(new team) around pseudo-label switches)")
    print("=" * 70)
    lag_res = compute_lag_probe(p_free_dict, ctx.lab, FPS=FPS)
    print(f"{'method':<16} {'cross 0.5':>10} {'median cr':>10} {'p25':>7} {'p75':>7}  t=-1s   t=0s  t=0.5s  t=1s   t=2s   t=5s")
    for name, r in lag_res.items():
        v = r["vals"]
        print(f"{name:<16} {r['cross']:+9.2f}s {r['median_cr']:+9.2f}s {r['p25']:+6.2f} {r['p75']:+6.2f}  "
              f"{v[-1]:.2f}   {v[0]:.2f}   {v[0.5]:.2f}   {v[1]:.2f}   {v[2]:.2f}   {v[5]:.2f}")

    # 12. Control lag diagnostic: replicate control_lag.py
    print("\n" + "=" * 70)
    print("Timing diagnostic: control_lag replication (switches on clear control changes)")
    print("=" * 70)
    res_real, res_hid, n_events = compute_control_lag(m_dict, ctx.lab, tr, FPS=FPS)
    print(f"Clear control changes evaluated: n={n_events}")
    print("\n[Real ball decode]")
    print(f"{'method':<16} {'median lag':>12} {'> 1.5s late':>14} {'never':>8}")
    for name in m_dict:
        r = res_real[name]
        print(f"{name:<16} {r['median_lag']:+11.2f}s {r['late_1_5_share']:13.1%} {r['n_never']:7d}")

    print("\n[Ball hidden in +-5s around each switch]")
    print(f"{'method':<16} {'median lag':>12} {'> 1.5s late':>14} {'never':>8}")
    for name in m_dict:
        r = res_hid[name]
        print(f"{name:<16} {r['median_lag']:+11.2f}s {r['late_1_5_share']:13.1%} {r['n_never']:7d}")

    total_time = time.time() - t0
    print("\n" + "=" * 70)
    print(f"exp-031 completed in {total_time:.1f}s ({total_time / 60:.1f} min)")
    print("=" * 70)


if __name__ == "__main__":
    main()
