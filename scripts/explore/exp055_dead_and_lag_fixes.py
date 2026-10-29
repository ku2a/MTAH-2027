"""exp-055: Fixes for long/merged stoppages (D) and possession switch lag, combined with GK fix (exp-054).

Evaluates three targeted fixes motivated by video inspection of the BAR-ATH overlays:
  1. GK fix (exp-054 / T15): clean wrong-end goalkeeper slots (slot 45 at H goal, slot 23 at A goal)
     in pseudo-labels and X_ball before training P_ball (`clean_ball`).
  2. Dead-ball (D) fix (D-T7):
     (a) Remove off-camera interpolated GK slots (`~np.isfinite(tr.velocidad)`) before computing
         `dead_features` and `counts` (in v4, the two stationary off-camera GKs inflated `f_lt05` from
         0.147 to 0.197 and `std_x` from 11.1 m to 17.0 m, shifting mean `p_dead` on BAR-ATH to 0.452).
     (b) Cap rolling context windows in `dead_features` from 32 s (`(1..32)`) to 8 s (`w8: (1,2,4,8)` or
         `w8f4: past<=8s, center/future<=4s`) so long surrounding stoppages do not smear `p_dead > 0.7`
         across 6-15 s of live play before goals or between two stoppages.
  3. Possession switch lag fix (T16):
     Keep `P_free` trained on `base` (stable team formation), while blending `P_ball` with `ctrl`
     (switch at frame 1 of clear control instead of frame 12) or `clean_mid` (switch at mid-flight only
     when flight <= 4 s and ball visible >= 50%, clamped to `ctrl` across long gaps).

Evaluated under the RV protocol (ideas/revalidation-test-plan.md):
  - Validator B (RV3 Metrica): 3 games, 54 paired 5-min blocks, native + 4 aligned donor masks,
    `cross` and `mid` GTs, D episode F1, seconds of live play bridged by merged D spells, and team switch lag.
  - BAR-ATH diagnostics & RV2 self-consistency guard (20 blocks x 5 seeds, realistic 50% ball hiding),
    plus read-only public window verification.

Run from repo root:
    OMP_NUM_THREADS=4 uv run python scripts/explore/exp055_dead_and_lag_fixes.py
"""
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "scripts", "explore"))
sys.path.insert(0, os.path.join(ROOT, "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402

import featlib  # noqa: E402
import rvlib  # noqa: E402
import make_submission as ms  # noqa: E402
import rv02_self_consistency as rv2  # noqa: E402
import rv03_metrica_official_gt as rv03  # noqa: E402
from deadlib import extend_only  # noqa: E402
from exp026_v5 import barath_inputs, logit, pseudo_labels, sig, team_lags  # noqa: E402
from exp053_short_spells import decode_cfg  # noqa: E402
from hmm3 import episode_scores, episodes, viterbi3  # noqa: E402
from metrica_lib import PITCH, load_game  # noqa: E402

FPS = 25
T0 = time.time()
OUT_DIR = os.path.join(featlib.OUT, "exp055")
os.makedirs(OUT_DIR, exist_ok=True)


def log(msg):
    print(f"[{time.time() - T0:6.1f}s] {msg}", flush=True)


def make_ctx(arr, cols, wins, max_fut=32):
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


def run_metrica_rv3(zs, cols):
    log("=== Section 1: Metrica RV3 (3 matches, 54 blocks, D episode F1, bridged play, lag) ===")
    bar_bv, _ = barath_inputs()
    z_pd_orig = np.load(os.path.join(featlib.OUT, "exp026_pdead.npz"))

    # Compute LOMO p_dead for real_w32, real_w8, real_w8f4
    pdead_lomo = {"v4_w32": {g: z_pd_orig[f"g{g}"] for g in (1, 2, 3)}}
    for dname, wins, mfut in [
        ("real_w32", (1, 2, 4, 8, 16, 32), 32),
        ("real_w8", (1, 2, 4, 8), 8),
        ("real_w8f4", (1, 2, 4, 8), 4),
    ]:
        tr_X, tr_y, te_X = {}, {}, {}
        for gid in (1, 2, 3):
            pl = zs[f"g{gid}_play"]
            dd = zs[f"g{gid}_dead"]
            Fc = make_ctx(zs[f"g{gid}_clean"], cols, wins, mfut)
            Ft = make_ctx(zs[f"g{gid}_tr_real"], cols, wins, mfut)
            te_X[gid] = Fc
            tr_X[gid] = np.concatenate([Fc[pl][::5], Ft[pl][::5]])
            tr_y[gid] = np.concatenate([dd[pl][::5], dd[pl][::5]])
        pdead_lomo[dname] = {}
        for gid in (1, 2, 3):
            others = [o for o in (1, 2, 3) if o != gid]
            clf = HistGradientBoostingClassifier(max_iter=300, random_state=0).fit(
                np.concatenate([tr_X[o] for o in others]), np.concatenate([tr_y[o] for o in others])
            )
            pdead_lomo[dname][gid] = clf.predict_proba(te_X[gid])[:, 1].astype(np.float32)

    games = {}
    for gid in (1, 2, 3):
        g = load_game(gid)
        zg = np.load(os.path.join(featlib.OUT, f"exp026_game{gid}.npz"))
        c_base = np.load(os.path.join(featlib.OUT, f"exp026_probs_game{gid}.npz"))
        c_ctrl = np.load(os.path.join(featlib.OUT, f"exp027_probs_game{gid}_ctrl.npz"))
        c_mid = np.load(os.path.join(featlib.OUT, f"exp027_probs_game{gid}_mid.npz"))
        periods = [tuple(map(int, p)) for p in zg["periods"]]
        play = g.period > 0
        gts, _ = rv03.official_style_gts(g)
        for k in gts:
            gts[k][~play] = 3
        native = np.isfinite(g.ball[:, 0])
        amasks = rv03.aligned_masks(g, native, periods, bar_bv)
        L, W = PITCH
        bx, by = g.ball[:, 0], g.ball[:, 1]
        with np.errstate(invalid="ignore"):
            ball_out = (
                (bx < -ms.OUT_MARGIN) | (bx > L + ms.OUT_MARGIN)
                | (by < -ms.OUT_MARGIN) | (by > W + ms.OUT_MARGIN)
            )
        team = pseudo_labels(zg["dmin"], zg["near_team"], native, periods)
        prior = float(np.mean((team == 1)[play & native & (team >= 0)]))
        games[gid] = dict(
            g=g, periods=periods, play=play, gts=gts, native=native, amasks=amasks,
            ball_out=ball_out, prior=prior, base=c_base, ctrl=c_ctrl, mid=c_mid,
            blocks=rvlib.block_starts(periods),
        )

    variants = [
        ("v4 baseline", "v4_w32", lambda gm: (sig(logit(gm["base"]["p_ball"]) + logit(gm["base"]["p_free"]) - logit(gm["prior"])), gm["base"]["p_free"]), 0.85),
        ("D(real_w32)", "real_w32", lambda gm: (sig(logit(gm["base"]["p_ball"]) + logit(gm["base"]["p_free"]) - logit(gm["prior"])), gm["base"]["p_free"]), 0.85),
        ("D(real_w8)", "real_w8", lambda gm: (sig(logit(gm["base"]["p_ball"]) + logit(gm["base"]["p_free"]) - logit(gm["prior"])), gm["base"]["p_free"]), 0.85),
        ("D(real_w8f4)", "real_w8f4", lambda gm: (sig(logit(gm["base"]["p_ball"]) + logit(gm["base"]["p_free"]) - logit(gm["prior"])), gm["base"]["p_free"]), 0.85),
        ("Lag(0.5b+0.5ctrl)", "v4_w32", lambda gm: (sig(0.5 * logit(gm["base"]["p_ball"]) + 0.5 * logit(gm["ctrl"]["p_ball"]) + logit(gm["base"]["p_free"]) - logit(gm["prior"])), gm["base"]["p_free"]), 0.85),
        ("Lag(0.5b+0.5mid)", "v4_w32", lambda gm: (sig(0.5 * logit(gm["base"]["p_ball"]) + 0.5 * logit(gm["mid"]["p_ball"]) + logit(gm["base"]["p_free"]) - logit(gm["prior"])), gm["base"]["p_free"]), 0.85),
        ("D(w8) + Lag(0.5b+0.5ctrl)", "real_w8", lambda gm: (sig(0.5 * logit(gm["base"]["p_ball"]) + 0.5 * logit(gm["ctrl"]["p_ball"]) + logit(gm["base"]["p_free"]) - logit(gm["prior"])), gm["base"]["p_free"]), 0.85),
        ("D(w8) + Lag(0.5b+0.5mid)", "real_w8", lambda gm: (sig(0.5 * logit(gm["base"]["p_ball"]) + 0.5 * logit(gm["mid"]["p_ball"]) + logit(gm["base"]["p_free"]) - logit(gm["prior"])), gm["base"]["p_free"]), 0.85),
        ("D(w8f4) + Lag(0.5b+0.5mid)", "real_w8f4", lambda gm: (sig(0.5 * logit(gm["base"]["p_ball"]) + 0.5 * logit(gm["mid"]["p_ball"]) + logit(gm["base"]["p_free"]) - logit(gm["prior"])), gm["base"]["p_free"]), 0.85),
        ("D(w8) + Lag(0.5b+0.5mid) T0.6", "real_w8", lambda gm: (sig(0.5 * logit(gm["base"]["p_ball"]) + 0.5 * logit(gm["mid"]["p_ball"]) + logit(gm["base"]["p_free"]) - logit(gm["prior"])), gm["base"]["p_free"]), 0.60),
    ]

    rows = []
    block_scores_aln = {}
    match_scores_aln = {}
    for vname, dkey, fn, temp in variants:
        ep_f1s, br_s, ov_s = [], [], []
        nat_c, aln_c, aln_m = [], [], []
        lags_vis = []
        blk_list = []
        for gid in (1, 2, 3):
            gm = games[gid]
            pd_g = pdead_lomo[dkey][gid]
            pv, pf = fn(gm)
            pt_nat = np.where(gm["native"], pv, pf)
            pred_nat = decode_cfg(pt_nat, pd_g, gm["prior"], gm["periods"], gm["native"], gm["ball_out"], temp, 3.0, 4.0, 1.0)
            sc = episode_scores(gm["g"].dead, pred_nat == 2, valid=gm["play"])
            ep_f1s.append(sc["f1"])
            pe, te = episodes((pred_nat == 2) & gm["play"]), episodes(gm["g"].dead & gm["play"])
            mrg, ovh = 0, 0
            for a, b in pe:
                ov = [i for i, (ta, tb) in enumerate(te) if min(b, tb) - max(a, ta) > 0]
                if len(ov) >= 2:
                    for k in range(len(ov) - 1):
                        mrg += max(0, te[ov[k + 1]][0] - te[ov[k]][1])
                if len(ov) >= 1:
                    ovh += max(0, te[ov[0]][0] - a) + max(0, b - te[ov[-1]][1])
            br_s.append(mrg / 25.0)
            ov_s.append(ovh / 25.0)
            nat_c.append(rvlib.spell_f1(gm["gts"]["cross"], pred_nat))
            runs = featlib.pm.valid_runs(gm["gts"]["cross"])
            for l, v in team_lags(gm["gts"]["cross"], pred_nat, gm["native"], runs):
                if v and np.isfinite(l):
                    lags_vis.append(l)

            ac, am = [], []
            b_ac = np.zeros(len(gm["blocks"]))
            for mk, vis in gm["amasks"].items():
                pt = np.where(vis, pv, pf)
                pr = decode_cfg(pt, pd_g, gm["prior"], gm["periods"], vis, gm["ball_out"], temp, 3.0, 4.0, 1.0)
                ac.append(rvlib.spell_f1(gm["gts"]["cross"], pr))
                am.append(rvlib.spell_f1(gm["gts"]["mid"], pr))
                for bi, s in enumerate(gm["blocks"]):
                    b_ac[bi] += rvlib.spell_f1(gm["gts"]["cross"][s:s + rvlib.BLOCK], pr[s:s + rvlib.BLOCK]) / len(gm["amasks"])
            aln_c.append(np.mean(ac))
            aln_m.append(np.mean(am))
            blk_list.extend(b_ac)
        block_scores_aln[vname] = np.array(blk_list)
        match_scores_aln[vname] = np.array(aln_c)
        lv = np.array(lags_vis)
        ref_blk = block_scores_aln["v4 baseline"]
        ref_m = match_scores_aln["v4 baseline"]
        d_blk = block_scores_aln[vname] - ref_blk
        d_m = match_scores_aln[vname] - ref_m
        m_wl = f"{int((d_m > 1e-9).sum())}/{int((d_m < -1e-9).sum())}"
        b_wl = f"{int((d_blk > 1e-9).sum())}/{int((d_blk < -1e-9).sum())}"
        row = dict(
            variant=vname, D_epF1=np.mean(ep_f1s), bridged_s=np.sum(br_s), overhang_s=np.sum(ov_s),
            nat_cross=np.mean(nat_c), aln_cross=np.mean(aln_c), aln_mid=np.mean(aln_m),
            delta_aln_cross=np.mean(d_m), match_WL=m_wl, block_WL=b_wl,
            lag_med_s=np.median(lv), lag_gt15=np.mean(lv > 1.5),
        )
        rows.append(row)
        log(
            f"Metrica {vname:<28} | D_F1={row['D_epF1']:.3f} br={row['bridged_s']:4.1f}s | "
            f"nat={row['nat_cross']:.4f} aln_c={row['aln_cross']:.4f} ({row['delta_aln_cross']:+.4f}, M:{m_wl} B:{b_wl}) "
            f"aln_m={row['aln_mid']:.4f} | lag={row['lag_med_s']:+.2f}s (>1.5s={row['lag_gt15']:.1%})"
        )
    df_m = pd.DataFrame(rows)
    df_m.to_csv(os.path.join(OUT_DIR, "metrica_rv3.csv"), index=False)
    return df_m


def run_barath(zs, cols):
    log("\n=== Section 2: BAR-ATH Diagnostics, Lag, RV2 Guard, and Read-Only Public Window ===")
    m_v4 = rvlib.load_build("v4")
    periods = m_v4["periods"]
    play = m_v4["play"]
    bv = m_v4["bv"]
    gt_bar = featlib.gt_codes()

    zc = np.load(os.path.join(OUT_DIR, "bar_clean_probs.npz"))
    zd = np.load(os.path.join(OUT_DIR, "pdead_bar.npz"))
    sp_bar_real = pd.Series(zs["bar_real"][:, cols.index("sp_mean")]).rolling(50, center=True, min_periods=1).mean().values

    team, dmin, near_team = zc["team_cln"], zc["dmin_cln"], zc["near_team_cln"]
    n = len(team)
    pub = np.zeros(n, bool)
    pub[featlib.LO - 1500:featlib.HI + 1500] = True
    pred_v4 = rvlib.decode(m_v4, bv)

    pf4 = m_v4["p_free"]
    pb_b = zc["p_ball_base"]
    pb_c = zc["p_ball_ctrl"]
    pb_m = zc["p_ball_cmid"]
    lpc = ms._logit(zc["prior_base"])

    pv_gk_b = ms._sigmoid(ms._logit(pb_b) + ms._logit(pf4) - lpc)
    pv_gk_50c = ms._sigmoid(0.5 * ms._logit(pb_b) + 0.5 * ms._logit(pb_c) + ms._logit(pf4) - lpc)
    pv_gk_50m = ms._sigmoid(0.5 * ms._logit(pb_b) + 0.5 * ms._logit(pb_m) + ms._logit(pf4) - lpc)

    cands = [
        ("0. v4 baseline", m_v4["p_vis"], pf4, "v4", m_v4["prior"], 0.85),
        ("1. GK clean_ball (exp-054)", pv_gk_b, pf4, "v4", zc["prior_base"], 0.85),
        ("2a. D(real_w32) only", m_v4["p_vis"], pf4, "real_w32", m_v4["prior"], 0.85),
        ("2b. D(real_w8) only", m_v4["p_vis"], pf4, "real_w8", m_v4["prior"], 0.85),
        ("2c. D(real_w8f4) only", m_v4["p_vis"], pf4, "real_w8f4", m_v4["prior"], 0.85),
        ("3a. GK + D(real_w32)", pv_gk_b, pf4, "real_w32", zc["prior_base"], 0.85),
        ("3b. GK + D(real_w8)", pv_gk_b, pf4, "real_w8", zc["prior_base"], 0.85),
        ("3c. GK + D(real_w8f4)", pv_gk_b, pf4, "real_w8f4", zc["prior_base"], 0.85),
        ("4a. GK + Lag(0.5b+0.5ctrl)", pv_gk_50c, pf4, "v4", zc["prior_base"], 0.85),
        ("4b. GK + Lag(0.5b+0.5cmid)", pv_gk_50m, pf4, "v4", zc["prior_base"], 0.85),
        ("5a. GK + D(w32) + Lag(0.5c)", pv_gk_50c, pf4, "real_w32", zc["prior_base"], 0.85),
        ("5b. GK + D(w8) + Lag(0.5c)", pv_gk_50c, pf4, "real_w8", zc["prior_base"], 0.85),
        ("5c. GK + D(w32) + Lag(0.5m)", pv_gk_50m, pf4, "real_w32", zc["prior_base"], 0.85),
        ("5d. GK + D(w8) + Lag(0.5m)", pv_gk_50m, pf4, "real_w8", zc["prior_base"], 0.85),
        ("5e. GK + D(w8) + Lag(0.5m) T0.6", pv_gk_50m, pf4, "real_w8", zc["prior_base"], 0.60),
    ]

    # Precompute RV2 masks (5 seeds)
    tr = featlib.load_tracking()
    hz = rv2.gap_hazard(m_v4, tr)
    del tr
    lengths = np.array([b - a for a, b in rv2.episodes(~bv & play) if b - a >= FPS])
    graded = rv2.graded_mask(len(bv)) & play
    starts = rv2.block_starts(rv2.GRADED)
    rv2.HIDE_FRAC = 0.5
    rv2_masks = [rv2.make_mask(m_v4, hz, lengths, np.random.default_rng(s)) for s in rv2.SEEDS]

    rows = []
    guard_self_blocks = {}
    for name, pv, pf, pd_key, pr_val, temp in cands:
        pd_arr = zd[pd_key]
        ov = dict(p_vis=pv, p_free=pf, p_dead=pd_arr, prior=float(pr_val), temp=temp)
        pred = rvlib.decode(m_v4, bv, **ov)

        # RV2 guard (ref_self across 20 blocks x 5 seeds)
        blk_sc = np.zeros(len(starts))
        for vis_m in rv2_masks:
            pr_m = rvlib.decode(m_v4, vis_m, **ov)
            blk_sc += np.array(rv2.block_scores(pred, pr_m, starts, graded)) / len(rv2_masks)
        guard_self_blocks[name] = blk_sc
        d_guard = blk_sc - guard_self_blocks["0. v4 baseline"]

        # Turnover lag
        lags, nevers = [], []
        for c in np.where((team[1:] != team[:-1]) & (team[1:] >= 0) & (team[:-1] >= 0))[0] + 1:
            ctrl = c - featlib.CTRL_FRAMES
            a, b = ctrl - 5 * FPS, ctrl + 10 * FPS
            if a < 0 or b >= n or pub[a:b].any() or not play[a:b].all() or bv[ctrl - FPS:ctrl + 2 * FPS].mean() < 0.9:
                continue
            new = team[c]
            if (pred[ctrl - 2 * FPS:ctrl] == 2).any() or (pred[ctrl:ctrl + 3 * FPS] == 2).any():
                continue
            if np.mean(team[c:c + 5 * FPS] == new) < 0.8:
                continue
            hit = np.where(pred[ctrl:b] == new)[0]
            first = ctrl + hit[0] if len(hit) else None
            lag = 10.0 if first is None else (first - ctrl) / FPS
            if first is not None and pred[ctrl - 1] == new:
                k = ctrl - 1
                while k > a and pred[k - 1] == new:
                    k -= 1
                lag = (k - ctrl) / FPS
            lags.append(lag)
            nevers.append(first is None)
        lags, nevers = np.array(lags), np.array(nevers)
        l = lags[~nevers]

        # Fast live bursts swallowed inside D
        fast = (sp_bar_real > 1.85) & ~m_v4["ball_out"]
        s_f = pd.Series(fast)
        fast_run = fast & (s_f.groupby(s_f.ne(s_f.shift()).cumsum()).transform("size").values >= 38)
        fast_sec = sum(int(fast_run[pa + a:pa + b].sum()) for pa, pb in periods for a, b in episodes(pred[pa:pb] == 2)) / 25.0

        ppm = rvlib.poss_per_min(pred, periods)
        f_pred = featlib.pm.fill_abstentions(pred.copy(), periods)
        spells = featlib.pm.possession_spells(f_pred, periods)
        short2 = np.mean([(b - a) < 2 * FPS for a, b, _ in spells])
        d_sh = np.mean(pred[play] == 2)
        diff = np.mean((pred != pred_v4)[play])

        # Public window read-only verification (spellF1 and macroF1)
        ev_pub = featlib.pm.evaluate(gt_bar, pred)
        sf1_pub = ev_pub["spell_f1_mean"]
        mf1_pub = ev_pub["macro_f1"]

        row = dict(
            variant=name, diff_v4=diff, d_share=d_sh, fast_in_d_s=fast_sec,
            ppm=ppm, short_lt2s=short2, lag_p50=np.median(l), lag_p75=np.percentile(l, 75),
            lag_gt1s=np.mean(l > 1.0), lag_never=nevers.mean(),
            guard_med=np.median(blk_sc), guard_delta_med=np.median(d_guard),
            pub_spellF1=sf1_pub, pub_macroF1=mf1_pub,
        )
        rows.append(row)
        log(
            f"BAR {name:<31} | diff={diff:5.2%} D%={d_sh:.3f} fastD={fast_sec:5.1f}s ppm={ppm:.2f} <2s={short2:4.1%} | "
            f"lag p50={row['lag_p50']:+.2f}s p75={row['lag_p75']:+.2f}s >1s={row['lag_gt1s']:4.1%} | "
            f"guard={row['guard_med']:.3f} ({row['guard_delta_med']:+.3f}) | pub sf1={sf1_pub:.4f} mf1={mf1_pub:.4f}"
        )
    df_b = pd.DataFrame(rows)
    df_b.to_csv(os.path.join(OUT_DIR, "barath_summary.csv"), index=False)
    return df_b


def main():
    zs = np.load(os.path.join(OUT_DIR, "base_signals_cache.npz"))
    cols = list(zs["cols"])
    run_metrica_rv3(zs, cols)
    run_barath(zs, cols)


if __name__ == "__main__":
    main()
