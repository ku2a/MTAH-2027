"""KI1: how much spellF1 is lost because some players are not visible (ceiling of player imputation).

Four conditions, all judged with the exact exp-068 judge (4 BAR-ATH donor masks, p_dead w8, decode_cfg T 0.85):

  a    deg/deg   v7deg LOMO models on degraded features, degraded p_dead (reference, exp-068 v7deg = 0.464)
  b    deg/full  the SAME v7deg LOMO models (retrained here, identical recipe) applied to FULL-player features;
                 P_free, P_ball and p_dead all from full players
  b'   deg/full  as b, but only P_free uses full players; P_ball and p_dead stay degraded
  c    clean/full models trained on clean features (exp-059 R_both), clean inputs (upper bound)

Stages, resumable per match (out/explore/ki1/):
  fit    retrain the v7deg LOMO GBMs of exp068 for one held-out match (same functions, seeds and hyperparameters),
         predict the FULL held-out features, and re-predict the DEGRADED ones as a sanity check against the
         exp-068 LOMO cache. Output out/explore/ki1/full_{gid}.npz.
  judge  decode and score conditions a, b, b', c on one match. Output out/explore/ki1/judge_{gid}.json.
  report judge.csv, acc_by_players.csv and the printed summary (aggregates only).

    OMP_NUM_THREADS=2 uv run python scripts/explore/ki1_missing_players.py

Only aggregates are printed. BAR-ATH enters only as the donor visibility masks (exp057 construction).
"""
import gc
import json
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

import dfl_lib  # noqa: E402
import exp068_dfl_degraded as e68  # noqa: E402
import exp068_dfl_judge as j68  # noqa: E402
from common import pm  # noqa: E402
from exp026_v5 import barath_inputs, logit, sig  # noqa: E402
from exp057_dfl_judge import decode, donor_masks, load_match, score  # noqa: E402

GIDS = dfl_lib.MATCHES
OUT = os.path.join(ROOT, "out", "explore", "ki1")
EXP057 = os.path.join(ROOT, "out", "explore", "exp057")
EXP059 = os.path.join(ROOT, "out", "explore", "exp059")
CONDITIONS = ("a", "b", "b_prime", "c")
T0 = time.time()
BIN_EDGES = (("le16", -1, 16), ("17_19", 17, 19), ("ge20", 20, 10**6))


def log(msg):
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def peak_rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def full_path(gid):
    return os.path.join(OUT, f"full_{gid}.npz")


def judge_path(gid):
    return os.path.join(OUT, f"judge_{gid}.json")


# ----------------------------------------------------------------------------- stage fit
def fit_full(gid):
    """v7deg LOMO for one held-out match, retrained with exp068's own functions."""
    path = full_path(gid)
    if os.path.exists(path):
        log(f"{gid}: fit cached, skip")
        return
    t0 = time.time()
    tr = [o for o in GIDS if o != gid]
    S = e68.stack([e68.train_block(o, "deg") for o in tr])
    cf, cb = e68.fit_models(S)
    prior = S["prior"]
    n_free, n_ball = len(S["yf"]), len(S["yb"])
    del S
    gc.collect()
    log(f"{gid}: v7deg retrained on {len(tr)} matches ({n_free} free rows, {n_ball} ball rows) "
        f"in {time.time() - t0:.0f}s")

    # held-out inputs: full players (exp057 cache) and degraded players (exp068 cache)
    fz = np.load(os.path.join(EXP057, f"feat_{gid}.npz"))
    dz = np.load(e68.deg_path("feat", gid))
    if list(fz["names_free"]) != list(dz["names_free"]) or list(fz["names_ball"]) != list(dz["names_ball"]):
        raise ValueError("feature names differ between exp057 (full) and exp068 (degraded) caches")
    if fz["X_free"].shape[1] != dz["X_free"].shape[1] or fz["X_ball"].shape[1] != dz["X_ball"].shape[1]:
        raise ValueError("feature widths differ between exp057 and exp068 caches")
    Xf_full, Xb_full = fz["X_free"], fz["X_ball"]
    p_free_full = e68.predict(cf, Xf_full)
    p_ball_full = e68.predict(cb, Xb_full)
    del Xf_full, Xb_full, fz
    Xf_deg, Xb_deg = dz["X_free"], dz["X_ball"]
    p_free_re = e68.predict(cf, Xf_deg)
    p_ball_re = e68.predict(cb, Xb_deg)
    del Xf_deg, Xb_deg, dz
    gc.collect()

    # sanity: retraining reproduces the exp-068 LOMO cache on the degraded held-out features
    lo = np.load(os.path.join(e68.OUT, f"lomo_{gid}.npz"))
    diff_f = float(np.max(np.abs(p_free_re - lo["p_free_v7deg"])))
    diff_b = float(np.max(np.abs(p_ball_re - lo["p_ball_v7deg"])))
    prior_ok = bool(np.isclose(float(lo["prior_train"]), float(prior)))
    log(f"{gid}: sanity vs exp068 lomo cache: max |dP_free| {diff_f:.2e}, max |dP_ball| {diff_b:.2e}, "
        f"prior equal {prior_ok}")
    np.savez_compressed(path, p_free_full=p_free_full, p_ball_full=p_ball_full, p_free_deg_re=p_free_re,
                        p_ball_deg_re=p_ball_re, prior_train=np.float32(prior),
                        max_diff_free=np.float64(diff_f), max_diff_ball=np.float64(diff_b),
                        prior_equal=np.bool_(prior_ok), n_train_free=np.int64(n_free), n_train_ball=np.int64(n_ball))
    del cf, cb, p_free_full, p_ball_full, p_free_re, p_ball_re
    gc.collect()
    log(f"{gid}: fit done in {time.time() - t0:.0f}s, peak RSS {peak_rss():.0f} MB")


# ----------------------------------------------------------------------------- stage judge
def conditions_for(gid, d_base, d_deg, z_deg, full, c59):
    """(ball emission, free emission, prior, p_dead w8) per condition, as the exp-068 judge expects."""
    v7 = j68.variants(d_deg, z_deg)["v7deg"]  # reference (a): same code path as exp068_dfl_judge
    pv_a, pf_a, prior_a = v7
    lp_full = logit(full["prior_train"])
    pf_full = full["p_free_full"]
    pb_full = full["p_ball_full"]
    pb_deg = z_deg["p_ball_v7deg"]
    pv_b = sig(logit(pb_full) + logit(pf_full) - lp_full)
    pv_bp = sig(logit(pb_deg) + logit(pf_full) - lp_full)
    prior_tr = float(full["prior_train"])
    lpf, lpb = logit(c59["p_free_real"]), logit(c59["p_ball_real"])
    pv_c = sig(lpb + lpf - logit(float(c59["prior_train"])))
    return {
        "a": (pv_a, pf_a, prior_a, d_deg["pdead"]["w8"]),
        "b": (pv_b, pf_full, prior_tr, d_base["pdead"]["w8"]),
        "b_prime": (pv_bp, pf_full, prior_tr, d_deg["pdead"]["w8"]),
        "c": (pv_c, c59["p_free_real"], float(c59["prior_train"]), d_base["pdead"]["w8"]),
    }


def judge_gid(gid, bv):
    path = judge_path(gid)
    if os.path.exists(path):
        log(f"{gid}: judge cached, skip")
        return
    t0 = time.time()
    d_base = load_match(gid)                       # full players: gt, native, ball_out, pdead (exp057)
    d_deg, z_deg = j68.degraded_match(gid)         # degraded players: probs, pdead (exp068); z_deg = lomo cache
    full = np.load(full_path(gid))
    c59 = np.load(os.path.join(EXP059, f"lomo_probs_{gid}.npz"))
    ref = np.load(os.path.join(EXP057, f"ref_{gid}.npz"))
    status = ref["status"]
    codes = d_base["codes"]
    play = d_base["play"]
    n = d_base["n"]

    # frame-level inputs for the accuracy split: degraded visible-player count per play frame (exp068 stats)
    st_z = np.load(os.path.join(e68.OUT, f"stats_{gid}.npz"))
    vis_after = st_z["vis_after"]
    if len(vis_after) != int(play.sum()):
        raise ValueError(f"{gid}: visible-player counts ({len(vis_after)}) != play frames ({int(play.sum())})")
    vis_players = np.zeros(n, np.int16)
    vis_players[play] = vis_after
    live = play & (status == 1) & np.isin(codes, (pm.H, pm.A))

    conds = conditions_for(gid, d_base, d_deg, z_deg, full, c59)
    masks = donor_masks(play, bv)
    rows, acc = [], {}
    for cname in CONDITIONS:
        pv, pf, prior_v, pdead_w8 = conds[cname]
        dd = dict(d_base, prior=prior_v)
        for mname, vis in masks.items():
            pt = np.where(vis & d_base["native"], pv, pf)
            pred = decode(pt, pdead_w8, dd, vis, d_base["ball_out"])
            rows.append(dict(gid=gid, condition=cname, mask=mname, **score(d_base, pred, vis)))
            correct = (pred == codes)
            for bname, lo_, hi_ in BIN_EDGES:
                sel = live & (vis_players >= lo_) & (vis_players <= hi_)
                for ball_key, ball_sel in (("yes", vis), ("no", ~vis), ("all", np.ones(n, bool))):
                    s = sel & ball_sel
                    k = f"{cname}|{bname}|{ball_key}"
                    a = acc.setdefault(k, [0, 0])
                    a[0] += int(np.sum(correct[s]))
                    a[1] += int(s.sum())
        log(f"{gid}: condition {cname} done")
    summary = {
        "gid": gid,
        "n_train_free": int(full["n_train_free"]),
        "acc": acc,
        "rows": [{k: (float(v) if isinstance(v, (float, np.floating)) else (int(v) if isinstance(v, (int, np.integer)) else v))
                  for k, v in r.items()} for r in rows],
    }
    with open(path, "w") as fh:
        json.dump(summary, fh)
    log(f"{gid}: judge done in {time.time() - t0:.0f}s, peak RSS {peak_rss():.0f} MB")
    del d_base, d_deg, z_deg, full, c59, ref, conds, masks, vis_players, live
    gc.collect()


# ----------------------------------------------------------------------------- stage report
def report():
    rows, acc = [], {}
    for gid in GIDS:
        with open(judge_path(gid)) as fh:
            js = json.load(fh)
        rows.extend(js["rows"])
        for k, (c, n) in js["acc"].items():
            a = acc.setdefault(k, [0, 0])
            a[0] += c
            a[1] += n
    df = pd.DataFrame(rows)
    cols = [c for c in df.columns if c not in ("gid", "condition", "mask")]
    dm = df.groupby(["gid", "condition"], as_index=False)[cols].mean()
    dm["mask"] = "donor_mean"
    full_df = pd.concat([df, dm], ignore_index=True)
    os.makedirs(OUT, exist_ok=True)
    full_df.to_csv(os.path.join(OUT, "judge.csv"), index=False)

    acc_rows = []
    for k, (c, n) in sorted(acc.items()):
        cname, bname, ball_key = k.split("|")
        acc_rows.append(dict(condition=cname, players_bin=bname, ball_visible=ball_key, frames=n,
                             accuracy=(c / n) if n else np.nan))
    pd.DataFrame(acc_rows).to_csv(os.path.join(OUT, "acc_by_players.csv"), index=False)

    # per-match table
    wide = dm.pivot(index="gid", columns="condition", values="sf1")
    for cname in ("b", "b_prime", "c"):
        wide[f"d_{cname}"] = wide[cname] - wide["a"]
    pd.set_option("display.width", 220)
    print("\n--- spellF1 per match (donor mean) ---")
    print(wide.round(4).to_string())
    print("\n--- means over matches (donor mean) ---")
    means = dm.groupby("condition")[["sf1", "mf1", "poss_pm", "rec_lt2", "rec_2to5", "rec_ge5"]].mean()
    print(means.loc[list(CONDITIONS)].round(4).to_string())
    print("\n--- deltas vs a (mean, wins/losses over 7 matches) ---")
    for cname in ("b", "b_prime", "c"):
        d_ = wide[f"d_{cname}"]
        print(f"{cname:8s} mean dSF1 {d_.mean():+.4f} | W/L {int((d_ > 1e-9).sum())}/{int((d_ < -1e-9).sum())} "
              f"| per-match min {d_.min():+.4f} max {d_.max():+.4f}")
    print("\n--- accuracy on live H/A frames by degraded visible-player count (pooled over matches and masks) ---")
    accdf = pd.DataFrame(acc_rows)
    sub = accdf[accdf["ball_visible"] == "all"].pivot(index="players_bin", columns="condition", values="accuracy")
    cnt = accdf[(accdf["ball_visible"] == "all") & (accdf["condition"] == "a")].set_index("players_bin")["frames"]
    print(sub.loc[[b for b, _, _ in BIN_EDGES], list(CONDITIONS)].round(4).to_string())
    print("frames per bin (condition a):", cnt.loc[[b for b, _, _ in BIN_EDGES]].to_dict())
    ball =accdf[(accdf["condition"] == "a") & (accdf["ball_visible"] != "all")]
    print("\nby ball visibility (donor mask), condition a:")
    print(ball.pivot(index="players_bin", columns="ball_visible", values="accuracy").round(4).to_string())
    print("\nsanity: exp068 v7deg reference (gid-level, from exp068 judge csv) vs a:")
    ref_csv = pd.read_csv(os.path.join(ROOT, "out", "explore", "exp068", "dfl_judge.csv"))
    ref_csv = ref_csv[ref_csv["variant"] == "v7deg"].groupby("gid")["sf1"].mean()
    print(f"  exp068 csv mean {ref_csv.mean():.4f}, ki1 a mean {wide['a'].mean():.4f}, "
          f"max |diff| per match {float(np.max(np.abs(ref_csv.loc[wide.index] - wide['a']))):.5f}")
    lc59 = pd.read_csv(os.path.join(EXP059, "judge.csv"))
    lc59 = lc59[(lc59["variant"] == "R_both") & (lc59["mask"] == "donor_mean")].set_index("gid")["sf1"]
    print(f"  exp059 R_both csv mean {lc59.mean():.4f}, ki1 c mean {wide['c'].mean():.4f}, "
          f"max |diff| per match {float(np.max(np.abs(lc59.loc[wide.index] - wide['c']))):.5f}")
    fits = []
    for gid in GIDS:
        z = np.load(full_path(gid))
        fits.append((gid, float(z["max_diff_free"]), float(z["max_diff_ball"]), bool(z["prior_equal"])))
    print("\nretraining sanity (max |diff| vs exp068 lomo cache, degraded held-out):")
    for gid, df_, db_, pe in fits:
        print(f"  {gid}: free {df_:.2e} ball {db_:.2e} prior_equal {pe}")
    print(f"\nwall time this run {time.time() - T0:.0f}s, peak RSS {peak_rss():.0f} MB")


def main():
    os.makedirs(OUT, exist_ok=True)
    bv = np.asarray(barath_inputs()[0], bool)
    todo = [g for g in GIDS if not os.path.exists(judge_path(g))]
    log(f"{len(GIDS) - len(todo)}/{len(GIDS)} matches judged; pending {todo}")
    for gid in GIDS:
        if os.path.exists(judge_path(gid)):
            continue
        fit_full(gid)
        judge_gid(gid, bv)
        gc.collect()
    if all(os.path.exists(judge_path(g)) for g in GIDS):
        report()
    else:
        log("not all matches done; rerun to resume")


if __name__ == "__main__":
    main()
