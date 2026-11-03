"""exp-062: confirm exp-059 (DFL real provider labels) on the Metrica judge, and isolate the prior confound.

Part A (stage `prior`, DFL, cheap): exp-059's R_both and v6 decoded with three priors:
  training prior (share of away among alive frames of the 6 training matches, as in exp-059),
  each match's v6 pseudo prior, and 0.5. Used both in the logit combination and in the decoder.
  Reference: v6 with its own pseudo prior. Also v6 with the training prior, to see the prior effect alone.

Part B (stage `metrica`, fully decoded RV3): replicates the Metrica judge of
exp055_dead_and_lag_fixes.py::run_metrica_rv3 (3 games, 54 five-minute blocks, native + 4 aligned donor
masks, `cross` and `mid` official-style GTs, decode_cfg temp 0.85 / 3.0 / 4.0 / 1.0, LOMO real_w8 p_dead).
Reference "v6" = D(w8) + Lag(0.5b+0.5mid). Candidates use P_ball / P_free trained on ALL 7 DFL matches with
provider labels (exp-059 settings and rows), with the DFL training prior or the Metrica pseudo prior.

Variants (p_ball, p_free) for Metrica, pb_base / pb_mid / pf_base from exp026/exp027 caches:
  v6        sig(0.5 logit(pb_base) + 0.5 logit(pb_mid) + logit(pf_base) - logit(prior_pseudo))
  R_ball    sig(logit(pb_dfl) + logit(pf_base) - logit(prior))
  R_free    sig(0.5 logit(pb_base) + 0.5 logit(pb_mid) + logit(pf_dfl) - logit(prior))
  R_both    sig(logit(pb_dfl) + logit(pf_dfl) - logit(prior))
  R_both_blend  sig(0.5 logit(pb_dfl) + 0.5 (0.5 logit(pb_base) + 0.5 logit(pb_mid)) + logit(pf_dfl) - logit(prior))

Run one stage at a time (memory), from the repo root:
    OMP_NUM_THREADS=2 uv run python scripts/explore/exp062_metrica_real_labels.py prior
    OMP_NUM_THREADS=2 uv run python scripts/explore/exp062_metrica_real_labels.py metrica

Outputs in out/explore/exp062/: dfl_prior_ablation.csv, metrica_rv3.csv. Only aggregates are printed.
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
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402

import exp055_dead_and_lag_fixes as e55  # noqa: E402  (make_ctx only)
import exp057_dfl_judge as e57  # noqa: E402
import exp059_dfl_real_labels as e59  # noqa: E402
import rv03_metrica_official_gt as rv03  # noqa: E402
import rvlib  # noqa: E402
from common import pm  # noqa: E402
from exp026_v5 import FPS, barath_inputs, logit, pseudo_labels, sig, team_lags  # noqa: E402
from exp053_short_spells import decode_cfg  # noqa: E402
from hmm3 import episode_scores  # noqa: E402
from make_submission import OUT_MARGIN  # noqa: E402
from metrica_lib import PITCH, load_game  # noqa: E402

OUT = os.path.join(ROOT, "out", "explore", "exp062")
EXP026 = os.path.join(ROOT, "out", "explore")
EXP055 = os.path.join(ROOT, "out", "explore", "exp055")
TEMP = 0.85
BLOCK = rvlib.BLOCK
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def peak_rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


# ----------------------------------------------------------------------------- Part A: DFL prior ablation
def stage_prior():
    os.makedirs(OUT, exist_ok=True)
    bv, _ = barath_inputs()
    bv = np.asarray(bv, bool)
    rows = []
    for gid in e59.GIDS:
        t0 = time.time()
        d = e57.load_match(gid)
        z = np.load(os.path.join(e59.OUT, f"lomo_probs_{gid}.npz"))
        pfr, pbr, p_tr = z["p_free_real"], z["p_ball_real"], float(z["prior_train"])
        masks = e57.donor_masks(d["play"], bv)
        lb6 = 0.5 * logit(d["p_base"]) + 0.5 * logit(d["p_mid"])
        lf_cur = logit(d["p_free"])
        lpb, lpf = logit(pbr), logit(pfr)
        specs = {
            "v6_pseudo_prior": (sig(lb6 + lf_cur - logit(d["prior"])), d["p_free"], d["prior"]),
            "v6_train_prior": (sig(lb6 + lf_cur - logit(p_tr)), d["p_free"], p_tr),
            "R_both_train_prior": (sig(lpb + lpf - logit(p_tr)), pfr, p_tr),
            "R_both_pseudo_prior": (sig(lpb + lpf - logit(d["prior"])), pfr, d["prior"]),
            "R_both_prior_0.5": (sig(lpb + lpf), pfr, 0.5),
        }
        for vname, (pv, pf, prior_v) in specs.items():
            dd = dict(d, prior=prior_v)
            for mname, vis in masks.items():
                pt = np.where(vis & d["native"], pv, pf)
                pred = e57.decode(pt, d["pdead"]["w8"], dd, vis, d["ball_out"])
                s = e57.score(d, pred, vis)
                rows.append(dict(gid=gid, variant=vname, prior=float(prior_v), mask=mname, sf1=s["sf1"],
                                 mf1=s["mf1"], ep_f1=s["ep_f1"], poss_pm=s["poss_pm"]))
        log(f"{gid}: train prior {p_tr:.3f}, pseudo prior {d['prior']:.3f}, judged in {time.time() - t0:.0f}s, "
            f"peak RSS {peak_rss():.0f} MB")
        del d, z, pfr, pbr

    df = pd.DataFrame(rows)
    cols = ["prior", "sf1", "mf1", "ep_f1", "poss_pm"]
    dm = df.groupby(["gid", "variant"], as_index=False)[cols].mean()
    # consistency with exp-059's judge.csv (v6 and R_both use the same inputs there)
    ref = pd.read_csv(os.path.join(e59.OUT, "judge.csv"))
    ref = ref[ref["mask"] == "donor_mean"]
    for ev, rv in (("v6_pseudo_prior", "v6"), ("R_both_train_prior", "R_both")):
        a = dm[dm.variant == ev].set_index("gid")["sf1"]
        b = ref[ref.variant == rv].set_index("gid")["sf1"]
        log(f"check vs exp059 judge.csv {rv}: max |diff| sf1 = {float(np.max(np.abs(a - b.reindex(a.index)))):.2e}")

    base = dm[dm.variant == "v6_pseudo_prior"].set_index("gid")["sf1"]
    out_rows = []
    for vname in dm.variant.unique():
        cur = dm[dm.variant == vname].set_index("gid")
        d_sf = cur["sf1"] - base
        wl = f"{int((d_sf > 1e-9).sum())}/{int((d_sf < -1e-9).sum())}"
        for gid in cur.index:
            out_rows.append(dict(variant=vname, gid=gid, prior=cur.loc[gid, "prior"], sf1=cur.loc[gid, "sf1"],
                                 mf1=cur.loc[gid, "mf1"], ep_f1=cur.loc[gid, "ep_f1"],
                                 poss_pm=cur.loc[gid, "poss_pm"], d_sf1_vs_v6=d_sf[gid], wl_vs_v6=""))
        out_rows.append(dict(variant=vname, gid="mean7", prior=cur["prior"].mean(), sf1=cur["sf1"].mean(),
                             mf1=cur["mf1"].mean(), ep_f1=cur["ep_f1"].mean(), poss_pm=cur["poss_pm"].mean(),
                             d_sf1_vs_v6=d_sf.mean(), wl_vs_v6=wl))
    out = pd.DataFrame(out_rows)
    out.to_csv(os.path.join(OUT, "dfl_prior_ablation.csv"), index=False)
    pd.set_option("display.width", 220)
    summ = out[out.gid == "mean7"][["variant", "prior", "sf1", "mf1", "ep_f1", "poss_pm", "d_sf1_vs_v6", "wl_vs_v6"]]
    print("\n--- DFL prior ablation, donor mean over 7 matches, W/L vs v6 (pseudo prior) ---", flush=True)
    print(summ.round(4).to_string(index=False), flush=True)
    sf = dm.pivot(index="gid", columns="variant", values="sf1")
    print("\n--- spellF1 per match (donor mean) ---", flush=True)
    print(sf.round(4).to_string(), flush=True)
    log(f"prior stage done, peak RSS {peak_rss():.0f} MB")


# ----------------------------------------------------------------------------- Part B: Metrica RV3, decoded
def metrica_lomo_pdead(zs, cols):
    """LOMO p_dead with the real_w8 context (exp055 run_metrica_rv3, dname real_w8)."""
    wins, mfut = (1, 2, 4, 8), 8
    tr_X, tr_y, te_X = {}, {}, {}
    for gid in (1, 2, 3):
        pl = zs[f"g{gid}_play"]
        dd = zs[f"g{gid}_dead"]
        Fc = e55.make_ctx(zs[f"g{gid}_clean"], cols, wins, mfut)
        Ft = e55.make_ctx(zs[f"g{gid}_tr_real"], cols, wins, mfut)
        te_X[gid] = Fc
        tr_X[gid] = np.concatenate([Fc[pl][::5], Ft[pl][::5]])
        tr_y[gid] = np.concatenate([dd[pl][::5], dd[pl][::5]])
    out = {}
    for gid in (1, 2, 3):
        others = [o for o in (1, 2, 3) if o != gid]
        clf = HistGradientBoostingClassifier(max_iter=300, random_state=0).fit(
            np.concatenate([tr_X[o] for o in others]), np.concatenate([tr_y[o] for o in others]))
        out[gid] = clf.predict_proba(te_X[gid])[:, 1].astype(np.float32)
    return out


def dfl_models():
    """DFL-trained P_free / P_ball on all 7 matches, exp-059 settings (3 seeds, alive, every 5th frame)."""
    blocks = [e59.train_rows(o) for o in e59.GIDS]
    S = e59.stack_blocks(blocks)
    del blocks
    log(f"all-7 DFL training: free {len(S['yf'])} rows, ball {len(S['yb'])} rows, prior {S['prior']:.4f}")
    mf = [e59.fit_gbm(S["Xf"], S["yf"], s) for s in e59.SEEDS]
    mb = [e59.fit_gbm(S["Xb"], S["yb"], s) for s in e59.SEEDS]
    return mf, mb, S["prior"]


def load_metrica_games(bar_bv):
    games = {}
    for gid in (1, 2, 3):
        g = load_game(gid)
        zg = np.load(os.path.join(EXP026, f"exp026_game{gid}.npz"))
        c_base = np.load(os.path.join(EXP026, f"exp026_probs_game{gid}.npz"))
        c_mid = np.load(os.path.join(EXP026, f"exp027_probs_game{gid}_mid.npz"))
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
            ball_out = ((bx < -OUT_MARGIN) | (bx > L + OUT_MARGIN) | (by < -OUT_MARGIN) | (by > W + OUT_MARGIN))
        team = pseudo_labels(zg["dmin"], zg["near_team"], native, periods)
        prior = float(np.mean((team == 1)[play & native & (team >= 0)]))
        games[gid] = dict(
            g=g, gid=gid, periods=periods, play=play, gts=gts, native=native, amasks=amasks,
            ball_out=ball_out, prior_pseudo=prior, blocks=rvlib.block_starts(periods),
            pb_base=c_base["p_ball"], pf_base=c_base["p_free"], pb_mid=c_mid["p_ball"],
            Xf=zg["X_free"], Xb=zg["X_ball"], names_f=[str(x) for x in zg["names_free"]],
            names_b=[str(x) for x in zg["names_ball"]],
        )
        del zg
    return games


def inputs(gm, vname, pk, pb_d, pf_d, prior_d):
    """(p_ball, p_free, prior) for a variant. pk: 'pseudo' (per-game Metrica prior) or 'dfl' (training prior)."""
    lb6 = 0.5 * logit(gm["pb_base"]) + 0.5 * logit(gm["pb_mid"])
    lf = logit(gm["pf_base"])
    if vname == "v6":
        return sig(lb6 + lf - logit(gm["prior_pseudo"])), gm["pf_base"], gm["prior_pseudo"]
    prior = gm["prior_pseudo"] if pk == "pseudo" else prior_d
    lp = logit(prior)
    lpb, lpf = logit(pb_d), logit(pf_d)
    if vname == "R_ball":
        return sig(lpb + lf - lp), gm["pf_base"], prior
    if vname == "R_free":
        return sig(lb6 + lpf - lp), pf_d, prior
    if vname == "R_both":
        return sig(lpb + lpf - lp), pf_d, prior
    if vname == "R_both_blend":
        return sig(0.5 * lpb + 0.5 * lb6 + lpf - lp), pf_d, prior
    raise ValueError(vname)


def eval_game(gm, pv, pf, prior, pd_g):
    g, periods, play, native = gm["g"], gm["periods"], gm["play"], gm["native"]
    cross, mid = gm["gts"]["cross"], gm["gts"]["mid"]
    pred_nat = decode_cfg(np.where(native, pv, pf), pd_g, prior, periods, native, gm["ball_out"], TEMP, 3.0, 4.0, 1.0)
    runs = pm.valid_runs(cross)
    lags = [lg for lg, v in team_lags(cross, pred_nat, native, runs) if v and np.isfinite(lg)]
    ac, am = [], []
    b_ac = np.zeros(len(gm["blocks"]))
    for vis in gm["amasks"].values():
        pr = decode_cfg(np.where(vis, pv, pf), pd_g, prior, periods, vis, gm["ball_out"], TEMP, 3.0, 4.0, 1.0)
        ac.append(rvlib.spell_f1(cross, pr))
        am.append(rvlib.spell_f1(mid, pr))
        for bi, s in enumerate(gm["blocks"]):
            b_ac[bi] += rvlib.spell_f1(cross[s:s + BLOCK], pr[s:s + BLOCK]) / len(gm["amasks"])
    sc = episode_scores(g.dead, pred_nat == 2, valid=play)
    return dict(nat=rvlib.spell_f1(cross, pred_nat), ep=sc["f1"], lags=lags,
                poss=rvlib.poss_per_min(pred_nat, periods), poss_gt=rvlib.poss_per_min(cross, periods),
                aln_c=float(np.mean(ac)), aln_m=float(np.mean(am)), blocks=b_ac)


def stage_metrica():
    os.makedirs(OUT, exist_ok=True)
    bar_bv, _ = barath_inputs()
    zs = np.load(os.path.join(EXP055, "base_signals_cache.npz"))
    cols = list(zs["cols"])
    pdead = metrica_lomo_pdead(zs, cols)
    del zs
    log("LOMO p_dead real_w8 done")

    games = load_metrica_games(bar_bv)
    mf, mb, prior_dfl = dfl_models()
    names_f, names_b = e59.names_check()
    for gid, gm in games.items():
        if gm["names_f"] != [str(x) for x in names_f] or gm["names_b"] != [str(x) for x in names_b]:
            raise ValueError("Metrica feature names differ from the DFL inputs")
        gm["pf_dfl"] = np.mean([c.predict_proba(gm["Xf"])[:, 1] for c in mf], axis=0).astype(np.float32)
        gm["pb_dfl"] = np.mean([c.predict_proba(gm["Xb"])[:, 1] for c in mb], axis=0).astype(np.float32)
        del gm["Xf"], gm["Xb"]
        log(f"metrica {gid}: names equal DFL inputs, pseudo prior {gm['prior_pseudo']:.3f}, "
            f"DFL prior {prior_dfl:.3f}, peak RSS {peak_rss():.0f} MB")
    del mf, mb

    specs = [("v6 (ref)", "v6", "pseudo")]
    for pk in ("dfl", "pseudo"):
        for vname in ("R_both", "R_ball", "R_free", "R_both_blend"):
            specs.append((vname, vname, pk))

    res = {}
    for label, vname, pk in specs:
        per = {}
        for gid, gm in games.items():
            pv, pf, prior = inputs(gm, vname, pk, gm["pb_dfl"], gm["pf_dfl"], prior_dfl)
            per[gid] = eval_game(gm, pv, pf, prior, pdead[gid])
        res[(label, pk)] = per
        log(f"{label} [{pk} prior] done, peak RSS {peak_rss():.0f} MB")

    ref = res[("v6 (ref)", "pseudo")]
    ref_c = np.array([ref[g]["aln_c"] for g in (1, 2, 3)])
    ref_blk = np.concatenate([ref[g]["blocks"] for g in (1, 2, 3)])
    rows = []
    for (label, pk), per in res.items():
        nat = np.array([per[g]["nat"] for g in (1, 2, 3)])
        ac = np.array([per[g]["aln_c"] for g in (1, 2, 3)])
        am = np.array([per[g]["aln_m"] for g in (1, 2, 3)])
        ep = np.array([per[g]["ep"] for g in (1, 2, 3)])
        blk = np.concatenate([per[g]["blocks"] for g in (1, 2, 3)])
        lags = np.concatenate([per[g]["lags"] for g in (1, 2, 3)]) if any(len(per[g]["lags"]) for g in (1, 2, 3)) else np.array([np.nan])
        poss = np.mean([per[g]["poss"] for g in (1, 2, 3)])
        poss_gt = np.mean([per[g]["poss_gt"] for g in (1, 2, 3)])
        d_m = ac - ref_c
        d_b = blk - ref_blk
        rows.append(dict(
            variant=label, prior=("DFL training" if pk == "dfl" else "Metrica pseudo"),
            native_cross=nat.mean(), aln_cross=ac.mean(), aln_mid=am.mean(), delta_aln_cross=d_m.mean(),
            match_WL=f"{int((d_m > 1e-9).sum())}/{int((d_m < -1e-9).sum())}",
            block_WL=f"{int((d_b > 1e-9).sum())}/{int((d_b < -1e-9).sum())}",
            D_epF1=ep.mean(), lag_med_s=float(np.median(lags)), lag_gt15=float(np.mean(np.abs(lags) > 1.5)),
            poss_pm_pred=poss, poss_pm_gt=poss_gt, n_blocks=len(blk),
        ))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "metrica_rv3.csv"), index=False)
    pd.set_option("display.width", 240)
    pd.set_option("display.max_columns", 30)
    print("\n--- Metrica RV3 decoded (mean of 3 games; blocks 54) ---", flush=True)
    print(df.round(4).to_string(index=False), flush=True)

    # reproduction check against exp055's recorded reference row
    csv55 = pd.read_csv(os.path.join(EXP055, "metrica_rv3.csv"))
    r55 = csv55[csv55.variant == "D(w8) + Lag(0.5b+0.5mid)"].iloc[0]
    print(f"\nreproduction vs exp055 row: native {df.native_cross[0]:.6f} vs {r55.nat_cross:.6f}; "
          f"aligned cross {df.aln_cross[0]:.6f} vs {r55.aln_cross:.6f}; aligned mid {df.aln_mid[0]:.6f} vs "
          f"{r55.aln_mid:.6f}; D_epF1 {df.D_epF1[0]:.6f} vs {r55.D_epF1:.6f}; lag {df.lag_med_s[0]:+.2f} vs "
          f"{r55.lag_med_s:+.2f}", flush=True)
    log(f"metrica stage done, peak RSS {peak_rss():.0f} MB")


def main(argv):
    stage = argv[0] if argv else "all"
    if stage in ("prior", "all"):
        stage_prior()
    if stage in ("metrica", "all"):
        stage_metrica()
    if stage not in ("prior", "metrica", "all"):
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
