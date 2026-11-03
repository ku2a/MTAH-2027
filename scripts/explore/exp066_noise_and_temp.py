"""exp-066 (XV3 + XM5 slice): noise floor of the external DFL judge, and decoder temperature for R_both.

Part A (noise floor). Same judge as exp057/exp059 (decode_cfg, ball_out on, pdead w8, T 0.85), changing only:
  seeds   GBM random seeds of the within-match oof models P_free, P_ball base and P_ball mid (v6), and of the
          LOMO DFL models (R_both). Alternative seed sets a1 = (10, 11, 12), a2 = (20, 21, 22); the reference is
          SEEDS = (0, 1, 2) (the stored caches of exp057 / exp059).
  offsets donor-mask offsets: 20k/60k/100k/140k instead of 0/40k/80k/120k (judge score = mean over the 4 masks).
  Null deltas: D = score(alt) - score(reference), per match and 7-match mean, for v6 and R_both. The gap
  G = R_both - v6 is also recomputed under each null (same seed set / offset set for both models).

Part B (temperature). R_both and v6 (reference seeds) decoded at temp in {0.4 ... 1.25} x poss_per_min in {3, 4}
  on the 4 standard donor masks. The setting is chosen on DFL-tune (5 matches) and reported on DFL-test (2).

Stages (one process at a time, OMP_NUM_THREADS=2):
    python scripts/explore/exp066_noise_and_temp.py oof GID [check]   alt-seed oof models for one match
    python scripts/explore/exp066_noise_and_temp.py lomo SET          alt-seed LOMO fits of R_both (all 7 folds)
    python scripts/explore/exp066_noise_and_temp.py judge GID         noise judge rows for one match
    python scripts/explore/exp066_noise_and_temp.py temp GID          temperature x poss_per_min grid for one match
    python scripts/explore/exp066_noise_and_temp.py report            writes noise.csv and temp_grid.csv

Outputs in out/explore/exp066/ (only aggregates are printed; DFL is public, BAR-ATH only as a visibility mask).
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

import dfl_lib  # noqa: E402
import featlib  # noqa: E402
from exp026_v5 import FPS, SEEDS, OFFSETS, barath_inputs, logit, sig, oof, pseudo_labels  # noqa: E402
from exp053_short_spells import decode_cfg  # noqa: E402
from exp057_dfl_judge import OUT as EXP057, load_match, score  # noqa: E402
import exp059_dfl_real_labels as e59  # noqa: E402

OUT = os.path.join(ROOT, "out", "explore", "exp066")
PARTS = os.path.join(OUT, "parts")
SEED_ALT = {"a1": (10, 11, 12), "a2": (20, 21, 22)}
REF_SEEDS = "s0"
OFF_ALT = (20000, 60000, 100000, 140000)
TEMP_GRID = (0.4, 0.5, 0.6, 0.7, 0.85, 1.0, 1.25)
PPM_GRID = (3.0, 4.0)
TEMP_J = 0.85
TUNE = ("J03WOH", "J03WOY", "J03WPY", "J03WQQ", "J03WR9")
TEST = ("J03WMX", "J03WN1")
GIDS = dfl_lib.MATCHES
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def peak_rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def donor_masks_off(play, bv, offsets):
    """exp057 construction (cyclic over the play frames), BAR-ATH pattern alone, for the given offsets."""
    pidx = np.flatnonzero(play)
    out = {}
    for o in offsets:
        m = np.zeros(len(play), bool)
        m[pidx] = bv[(o + np.arange(len(pidx))) % len(bv)]
        out[f"donor{o // 1000}k"] = m
    return out


def v6_ball(p_base, p_mid, p_free, prior):
    """v6 ball emission: logit blend of base and mid, with the free term and the pseudo-label prior."""
    lb = 0.5 * logit(p_base) + 0.5 * logit(p_mid)
    return sig(lb + logit(p_free) - logit(prior))


def probs_ref(gid):
    z = np.load(os.path.join(EXP057, f"probs_{gid}.npz"))
    return dict(p_free=z["p_free"], p_base=z["p_ball_base"], p_mid=z["p_ball_mid"])


def probs_alt(gid, src):
    z = np.load(os.path.join(OUT, f"oof_{gid}_{src}.npz"))
    return dict(p_free=z["p_free"], p_base=z["p_ball_base"], p_mid=z["p_ball_mid"])


def lomo_ref(gid):
    z = np.load(os.path.join(e59.OUT, f"lomo_probs_{gid}.npz"))
    return z["p_free_real"], z["p_ball_real"], float(z["prior_train"])


def lomo_alt(gid, src):
    z = np.load(os.path.join(OUT, f"lomo_{src}_{gid}.npz"))
    return z["p_free_real"], z["p_ball_real"], float(z["prior_train"])


def row_of(gid, model, src, offs, mask, r):
    return dict(gid=gid, model=model, seedset=src, offsets=offs, mask=mask, **r)


# ----------------------------------------------------------------------------- stage oof
def stage_oof(gid, check=False):
    """Within-match oof models (exp057 recipe) with the alternative seed sets."""
    os.makedirs(OUT, exist_ok=True)
    d = load_match(gid)
    z = np.load(os.path.join(EXP057, f"feat_{gid}.npz"))
    Xf, Xb, dmin, near_team = z["X_free"], z["X_ball"], z["dmin"], z["near_team"]
    native, periods, play = d["native"], d["periods"], d["play"]
    team_b = pseudo_labels(dmin, near_team, native, periods)
    train = play & native & (team_b >= 0)
    y = (team_b == 1).astype(np.int8)
    team_m = featlib.timed_team_labels(dmin, near_team, native, periods, "mid")
    train_m = play & native & (team_m >= 0)
    y_m = (team_m == 1).astype(np.int8)
    sets = dict(SEED_ALT)
    if check:
        sets[REF_SEEDS] = SEEDS
    for src, seeds in sets.items():
        t0 = time.time()
        pf = np.mean([oof(Xf, y, train, play, s) for s in seeds], 0).astype(np.float32)
        pb = np.mean([oof(Xb, y, train, play, s) for s in seeds], 0).astype(np.float32)
        pmid = np.mean([oof(Xb, y_m, train_m, play, s) for s in seeds], 0).astype(np.float32)
        if src == REF_SEEDS:
            ref = probs_ref(gid)
            diff = max(np.nanmax(np.abs(pf - ref["p_free"])), np.nanmax(np.abs(pb - ref["p_base"])),
                       np.nanmax(np.abs(pmid - ref["p_mid"])))
            log(f"{gid}: check, max |diff| vs exp057 cache {diff:.2e}")
            continue
        np.savez_compressed(os.path.join(OUT, f"oof_{gid}_{src}.npz"), p_free=pf, p_ball_base=pb, p_ball_mid=pmid)
        log(f"{gid} {src} {seeds}: done in {time.time() - t0:.0f}s, peak RSS {peak_rss():.0f} MB")
    del d, z, Xf, Xb


# ----------------------------------------------------------------------------- stage lomo
def stage_lomo(src):
    """R_both LOMO fits with the alternative seeds (exp059 recipe). With src == 's0' it only checks the cache."""
    os.makedirs(OUT, exist_ok=True)
    seeds = SEEDS if src == REF_SEEDS else SEED_ALT[src]
    blocks = {gid: e59.train_rows(gid) for gid in GIDS}
    for gid in GIDS:
        t0 = time.time()
        S = e59.stack_blocks([blocks[o] for o in GIDS if o != gid])
        z = np.load(os.path.join(EXP057, f"feat_{gid}.npz"))
        pf = e59.mean_proba(z["X_free"], S["Xf"], S["yf"], seeds=seeds)
        pb = e59.mean_proba(z["X_ball"], S["Xb"], S["yb"], seeds=seeds)
        if src == REF_SEEDS:
            ref_f, ref_b, _ = lomo_ref(gid)
            log(f"{gid}: check, max |diff| vs exp059 cache free {np.max(np.abs(pf - ref_f)):.2e}, "
                f"ball {np.max(np.abs(pb - ref_b)):.2e}")
        else:
            np.savez_compressed(os.path.join(OUT, f"lomo_{src}_{gid}.npz"), p_free_real=pf, p_ball_real=pb,
                                prior_train=np.float32(S["prior"]))
        log(f"{gid} {src}: LOMO fit done in {time.time() - t0:.0f}s, peak RSS {peak_rss():.0f} MB")
        del S, z, pf, pb


# ----------------------------------------------------------------------------- stage judge (noise)
def stage_judge(gid):
    os.makedirs(PARTS, exist_ok=True)
    d = load_match(gid)
    bv, _ = barath_inputs()
    bv = np.asarray(bv, bool)
    m_std = donor_masks_off(d["play"], bv, OFFSETS)
    m_alt = donor_masks_off(d["play"], bv, OFF_ALT)
    rows = []
    # v6: reference seeds with the standard and alternative donor offsets; alternative seed sets with the standard
    for src in (REF_SEEDS,) + tuple(SEED_ALT):
        p = probs_ref(gid) if src == REF_SEEDS else probs_alt(gid, src)
        pt = v6_ball(p["p_base"], p["p_mid"], p["p_free"], d["prior"])
        cfgs = [("std", m_std)] + ([("alt", m_alt)] if src == REF_SEEDS else [])
        for offs, masks in cfgs:
            for mname, vis in masks.items():
                pt_m = np.where(vis & d["native"], pt, p["p_free"])
                pred = decode_cfg(pt_m, d["pdead"]["w8"], d["prior"], d["periods"], vis, d["ball_out"],
                                  TEMP_J, 3.0, 4.0, 1.0)
                rows.append(row_of(gid, "v6", src, offs, mname, score(d, pred, vis)))
        log(f"{gid} v6 {src} done")
    # R_both: the same settings, LOMO refits with the alternative seeds
    for src in (REF_SEEDS,) + tuple(SEED_ALT):
        pfr, pbr, prior_tr = lomo_ref(gid) if src == REF_SEEDS else lomo_alt(gid, src)
        lpb, lpf, lp = logit(pbr), logit(pfr), logit(prior_tr)
        pt = sig(lpb + lpf - lp)
        cfgs = [("std", m_std)] + ([("alt", m_alt)] if src == REF_SEEDS else [])
        for offs, masks in cfgs:
            for mname, vis in masks.items():
                pt_m = np.where(vis & d["native"], pt, pfr)
                pred = decode_cfg(pt_m, d["pdead"]["w8"], prior_tr, d["periods"], vis, d["ball_out"],
                                  TEMP_J, 3.0, 4.0, 1.0)
                rows.append(row_of(gid, "R_both", src, offs, mname, score(d, pred, vis)))
        log(f"{gid} R_both {src} done")
    pd.DataFrame(rows).to_csv(os.path.join(PARTS, f"judge_{gid}.csv"), index=False)
    log(f"{gid} judge done, peak RSS {peak_rss():.0f} MB")


# ----------------------------------------------------------------------------- stage temp
def stage_temp(gid):
    os.makedirs(PARTS, exist_ok=True)
    d = load_match(gid)
    bv, _ = barath_inputs()
    bv = np.asarray(bv, bool)
    masks = donor_masks_off(d["play"], bv, OFFSETS)
    p = probs_ref(gid)
    pt6 = v6_ball(p["p_base"], p["p_mid"], p["p_free"], d["prior"])
    pfr, pbr, prior_tr = lomo_ref(gid)
    ptr = sig(logit(pbr) + logit(pfr) - logit(prior_tr))
    rows = []
    for model, pt, pf, prior in (("v6", pt6, p["p_free"], d["prior"]), ("R_both", ptr, pfr, prior_tr)):
        for temp in TEMP_GRID:
            for ppm in PPM_GRID:
                for mname, vis in masks.items():
                    pt_m = np.where(vis & d["native"], pt, pf)
                    pred = decode_cfg(pt_m, d["pdead"]["w8"], prior, d["periods"], vis, d["ball_out"],
                                      temp, ppm, 4.0, 1.0)
                    rows.append(dict(gid=gid, model=model, temp=temp, ppm=ppm, mask=mname, **score(d, pred, vis)))
        log(f"{gid} {model} grid done")
    pd.DataFrame(rows).to_csv(os.path.join(PARTS, f"temp_{gid}.csv"), index=False)
    log(f"{gid} temp done, peak RSS {peak_rss():.0f} MB")


# ----------------------------------------------------------------------------- report
def report():
    parts = [pd.read_csv(os.path.join(PARTS, f)) for f in sorted(os.listdir(PARTS)) if f.startswith("judge_")]
    jd = pd.concat(parts, ignore_index=True)
    jm = jd.groupby(["gid", "model", "seedset", "offsets"], as_index=False)[["sf1", "poss_pm", "pctD"]].mean()
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 40)
    # sanity: reference rows against the stored judges (exp057 v6, exp059 R_both at 0.85)
    j57 = pd.read_csv(os.path.join(EXP057, "judge.csv"))
    j57 = j57[(j57["mask"] == "donor_mean") & (j57["variant"] == "v6") & (j57["ballout"] == "on")]
    j59 = pd.read_csv(os.path.join(e59.OUT, "judge.csv"))
    j59 = j59[(j59["mask"] == "donor_mean") & (j59["variant"] == "R_both")]
    ref = jm[(jm["seedset"] == REF_SEEDS) & (jm["offsets"] == "std")]
    chk = ref.merge(j57[["gid", "sf1"]].rename(columns={"sf1": "exp057"}), on="gid").merge(
        j59[["gid", "sf1"]].rename(columns={"sf1": "exp059"}), on="gid", suffixes=("", "_r"))
    print("--- sanity: reference re-judge vs stored judges (spellF1 per match) ---", flush=True)
    print(chk[["gid", "model", "sf1", "exp057", "exp059"]].round(4).to_string(index=False), flush=True)
    # null deltas
    out = []
    base = jm[(jm["seedset"] == REF_SEEDS) & (jm["offsets"] == "std")].set_index(["model", "gid"])["sf1"]
    nulls = [("seed_a1", "a1", "std"), ("seed_a2", "a2", "std"), ("offsets_alt", REF_SEEDS, "alt")]
    for name, src, offs in nulls:
        for model in ("v6", "R_both"):
            cur = jm[(jm["seedset"] == src) & (jm["offsets"] == offs) & (jm["model"] == model)].set_index("gid")["sf1"]
            for gid in GIDS:
                out.append(dict(null=name, model=model, gid=gid, sf_ref=base[(model, gid)], sf_null=cur[gid],
                                delta=cur[gid] - base[(model, gid)]))
    nd = pd.DataFrame(out)
    # gap R_both - v6 under the reference and each null (same seed/offset set for both models)
    gap = []
    for name, src, offs in [("reference", REF_SEEDS, "std")] + nulls:
        g = jm[(jm["seedset"] == src) & (jm["offsets"] == offs)].pivot(index="gid", columns="model", values="sf1")
        gap.append(dict(null=name, gap_mean=float((g["R_both"] - g["v6"]).mean()),
                        gap_mean_tune=float((g["R_both"] - g["v6"]).loc[list(TUNE)].mean()),
                        gap_mean_test=float((g["R_both"] - g["v6"]).loc[list(TEST)].mean())))
    gap = pd.DataFrame(gap)
    summ = []
    for (name, model), g in nd.groupby(["null", "model"]):
        m7 = float(g["delta"].mean())
        summ.append(dict(null=name, model=model, mean7_delta=m7, abs_match_median=float(g["delta"].abs().median()),
                         abs_match_max=float(g["delta"].abs().max())))
    summ = pd.DataFrame(summ)
    nd_out = pd.concat([nd, pd.DataFrame([dict(null=r.null, model=r.model, gid="MEAN7", sf_ref=np.nan, sf_null=np.nan,
                                              delta=r.mean7_delta) for r in summ.itertuples()])], ignore_index=True)
    nd_out.to_csv(os.path.join(OUT, "noise.csv"), index=False)
    print("\n--- null deltas (spellF1, judge at T 0.85, 4-mask mean) ---", flush=True)
    print(summ.round(4).to_string(index=False), flush=True)
    print("\n--- per-match delta by null ---", flush=True)
    print(nd.pivot_table(index=["model", "null"], columns="gid", values="delta").round(4).to_string(), flush=True)
    print("\n--- gap R_both - v6 (7-match mean) under each null ---", flush=True)
    print(gap.round(4).to_string(index=False), flush=True)
    # temperature grid
    tparts = [pd.read_csv(os.path.join(PARTS, f)) for f in sorted(os.listdir(PARTS)) if f.startswith("temp_")]
    if tparts:
        td = pd.concat(tparts, ignore_index=True)
        tm = td.groupby(["gid", "model", "temp", "ppm"], as_index=False).agg(
            sf1=("sf1", "mean"), mf1=("mf1", "mean"), poss_pm=("poss_pm", "mean"), pctD=("pctD", "mean"),
            rec_lt2=("rec_lt2", "mean"), rec_2to5=("rec_2to5", "mean"), rec_ge5=("rec_ge5", "mean"))
        tm["split"] = np.where(tm["gid"].isin(TUNE), "tune", np.where(tm["gid"].isin(TEST), "test", "other"))
        tm.to_csv(os.path.join(OUT, "temp_grid.csv"), index=False)
        agg = tm.groupby(["model", "temp", "ppm", "split"])[["sf1", "poss_pm", "rec_lt2", "rec_2to5", "rec_ge5"]].mean()
        print("\n--- temperature grid, mean spellF1 by split (4-mask mean per match) ---", flush=True)
        print(agg.round(4).to_string(), flush=True)
        for model in ("R_both", "v6"):
            t = tm[(tm["model"] == model) & (tm["split"] == "tune")].groupby(["temp", "ppm"])["sf1"].mean()
            best = t.idxmax()
            te = tm[(tm["model"] == model) & (tm["split"] == "test") & (tm["temp"] == best[0]) & (tm["ppm"] == best[1])]
            print(f"{model}: tune-chosen temp {best[0]} ppm {best[1]} (tune {t.max():.4f}); DFL-test spellF1 "
                  f"{te['sf1'].mean():.4f}", flush=True)


def main(argv):
    if not argv:
        raise SystemExit(__doc__)
    cmd, rest = argv[0], argv[1:]
    if cmd == "oof":
        stage_oof(rest[0], check=len(rest) > 1 and rest[1] == "check")
    elif cmd == "lomo":
        stage_lomo(rest[0])
    elif cmd == "judge":
        stage_judge(rest[0])
    elif cmd == "temp":
        stage_temp(rest[0])
    elif cmd == "report":
        report()
    else:
        raise SystemExit(f"unknown stage {cmd}")
    log(f"peak RSS {peak_rss():.0f} MB")


if __name__ == "__main__":
    main(sys.argv[1:])
