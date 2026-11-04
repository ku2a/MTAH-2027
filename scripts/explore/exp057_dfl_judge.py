"""exp-057 step 2: judge the pipeline versions (v4, v6 and v6's pieces) on the 7 DFL/IDSSE matches.

Reads the caches of exp057_dfl_inputs.py (out/explore/exp057/{probs,pdead,ref}_{gid}.npz) and replicates
the Metrica judge of exp055 (run_metrica_rv3) on public data.

Variants (p_dead model, p_ball):
  v4     w32, base            (the pipeline before exp-055)
  D_w8   w8,  base            (dead model with 8 s context)
  Lag    w32, 0.5 base + 0.5 mid (logit space)
  v6     w8,  0.5 base + 0.5 mid
p_team = sig(logit(p_ball) + logit(p_free) - logit(prior)), blended in logit space for Lag.
Decoder: decode_cfg(temp 0.85, poss_per_min 3.0, min_dead_s 4.0, stops_per_min 1.0).

Visibility, leak-aware:
  donor_k (k = 4 cyclic offsets of exp026, 0/40k/80k/120k play frames): BAR-ATH ball-visibility pattern over
  the play frames. It is the `vis` passed to decode_cfg and team_lags, and it is NOT ANDed with the native mask.
  p_team = where(vis & native, p_ball, p_free): where the cleaned ball is missing (native = False, mostly
  dead frames) the ball emission is replaced by p_free. Share of play frames with donor = 1 and native = 0
  is reported as the leak exposure.
  native (diagnostic only, LEAKY): vis = native, the cleaned ball is present (~0% on dead, ~99% on alive).
Robustness: the same runs with ball_out forced to False.

Sanity rows (variant "provider_codes" and "decoder_on_provider"): the provider labels scored against
themselves, and the decoder fed with the provider labels as near-certain probabilities (p_team = P(away) 0.99 for A, 0.01 for
H, 0.5 for X; p_dead 0.99 / 0.01, vis = all play frames, no ball_out).

Outputs: out/explore/exp057/judge.csv (one row per run, plus donor_mean rows) and
out/explore/exp057/pred_{gid}.npz (decoded v4 and v6 per match, key "{variant}__{ballout}__{mask}").

    OMP_NUM_THREADS=4 uv run python scripts/explore/exp057_dfl_judge.py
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
import make_submission as ms  # noqa: E402
import rvlib  # noqa: E402
from common import pm  # noqa: E402
from exp026_v5 import FPS, OFFSETS, barath_inputs, logit, sig, team_lags  # noqa: E402
from exp053_short_spells import decode_cfg  # noqa: E402
from hmm3 import episode_scores  # noqa: E402

OUT = os.path.join(ROOT, "out", "explore", "exp057")
TEMP = 0.85
VARIANTS = (("v4", "w32", False), ("D_w8", "w8", False), ("Lag_mid", "w32", True), ("v6", "w8", True))
DONOR_NAMES = [f"donor{o // 1000}k" for o in OFFSETS]
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def load_match(gid):
    z = np.load(os.path.join(OUT, f"ref_{gid}.npz"))
    pr = np.load(os.path.join(OUT, f"probs_{gid}.npz"))
    pdz = np.load(os.path.join(OUT, f"pdead_{gid}.npz"))
    periods = [(int(a), int(b)) for a, b in z["periods"]]
    n = len(z["codes"])
    play = np.zeros(n, bool)
    for a, b in periods:
        play[a:b] = True
    codes = z["codes"].astype(np.int8)
    gt = codes.copy()
    gt[~play] = pm.X                      # outside the periods: not graded
    gt_fill = pm.fill_abstentions(gt.copy(), pm.valid_runs(gt))
    st = z["status"]
    return dict(
        gid=gid, n=n, periods=periods, play=play, codes=codes, gt=gt, gt_fill=gt_fill,
        dead_gt=play & (codes == pm.D), ball_out=z["ball_out"].astype(bool), native=z["native"].astype(bool),
        p_free=pr["p_free"], p_base=pr["p_ball_base"], p_mid=pr["p_ball_mid"], prior=float(pr["prior"]),
        pdead={"w32": pdz["p_dead_w32"], "w8": pdz["p_dead_w8"]},
        n_status_neg=int(np.sum(play & (st < 0))),
    )


def donor_masks(play, bv):
    """exp026 construction (cyclic over the play frames), but the BAR-ATH pattern alone, no native AND."""
    pidx = np.flatnonzero(play)
    out = {}
    for o, name in zip(OFFSETS, DONOR_NAMES):
        m = np.zeros(len(play), bool)
        m[pidx] = bv[(o + np.arange(len(pidx))) % len(bv)]
        out[name] = m
    return out


def p_ball_of(d, lag):
    """Ball emission (logit space) for the base or the base/mid blend, with the free term and prior."""
    lb = logit(d["p_base"])
    if lag:
        lb = 0.5 * lb + 0.5 * logit(d["p_mid"])
    return sig(lb + logit(d["p_free"]) - logit(d["prior"]))


def decode(pt, pdead, d, vis, bo):
    return decode_cfg(pt, pdead, d["prior"], d["periods"], vis, bo, TEMP, 3.0, 4.0, 1.0)


def score(d, pred, vis):
    """Official spell F1, frame macro F1, D episodes, possessions per minute, %D, switch lags, recall by length."""
    gt, periods, play = d["gt"], d["periods"], d["play"]
    runs = pm.valid_runs(gt)
    cm = pm.scored_confusion(pm.confusion(gt, pred))
    ep = episode_scores(d["dead_gt"], pred == pm.D, valid=play)
    minutes = sum(b - a for a, b in periods) / FPS / 60
    filled = pm.fill_abstentions(pred.copy(), runs)
    gs = pm.possession_spells(gt, runs)
    ps = pm.possession_spells(filled, runs)
    hit = np.zeros(len(gs), bool)
    for iou, i, _j in pm.spell_overlaps(gs, ps):
        if iou >= 0.5:
            hit[i] = True
    dur = np.array([b - a for a, b, _ in gs])
    rec = {}
    for name, sel in (("lt2", dur < 2 * FPS), ("2to5", (dur >= 2 * FPS) & (dur < 5 * FPS)), ("ge5", dur >= 5 * FPS)):
        rec[f"rec_{name}"] = float(hit[sel].mean()) if sel.any() else np.nan
        rec[f"n_{name}"] = int(sel.sum())
    lags = team_lags(d["gt_fill"], pred, vis, periods)
    lv = np.array([lg for lg, v in lags if v and np.isfinite(lg)])
    return dict(
        sf1=rvlib.spell_f1(gt, pred), mf1=pm.macro_f1(cm), acc=pm.accuracy(cm),
        ep_f1=ep["f1"], ep_prec=ep["prec"], ep_rec=ep["rec"],
        poss_pm=len(pm.possession_spells(pred, periods)) / minutes,
        pctD=float(np.mean(pred[play] == pm.D)),
        lag_med=float(np.median(lv)) if len(lv) else np.nan,
        lag_gt15=float(np.mean(np.abs(lv) > 1.5)) if len(lv) else np.nan,
        n_lag=len(lv), **rec,
    )


def provider_stats(d):
    """Provider labels (fills X inside the graded spans, as the scorer does for predictions)."""
    minutes = sum(b - a for a, b in d["periods"]) / FPS / 60
    return dict(poss_pm=len(pm.possession_spells(d["gt_fill"], d["periods"])) / minutes,
                pctD=float(np.mean(d["codes"][d["play"]] == pm.D)))


def process(gid, bv, rows, preds):
    t0 = time.time()
    d = load_match(gid)
    n_play = int(d["play"].sum())
    leak = {}
    masks = donor_masks(d["play"], bv)
    for name, m in masks.items():
        leak[name] = float(np.mean(m & ~d["native"]))       # share of all play-frame indices
    dv = np.mean([masks[k].sum() for k in DONOR_NAMES])
    leak_share = float(np.mean([np.sum(masks[k] & ~d["native"]) / max(masks[k].sum(), 1) for k in DONOR_NAMES]))
    log(f"=== {gid}: {d['n']} frames, periods {d['periods']}, play {n_play}, native on play "
        f"{float(np.mean(d['native'][d['play']])):.1%}, frames status<0 on play {d['n_status_neg']}")
    log(f"leak exposure: donor=1 & native=0 on play frames {np.mean([leak[k] for k in DONOR_NAMES]):.1%} "
        f"(of donor-visible frames {leak_share:.1%}); donor visibility share {dv / n_play:.1%}")
    masks["native"] = d["native"]
    no_bo = np.zeros(d["n"], bool)

    prov = provider_stats(d)
    # provider labels against themselves (X filled as the scorer does): spell F1 must be 1.0
    rows.append(dict(gid=gid, variant="provider_filled", ballout="-", mask="-", **score(d, d["gt_fill"], d["play"])))
    # p_team is P(away) (the training label is team == 1), so A gets 0.99 and H 0.01
    pred_s = decode(np.where(d["codes"] == pm.A, 0.99, np.where(d["codes"] == pm.H, 0.01, 0.5)).astype(np.float32),
                    np.where(d["codes"] == pm.D, 0.99, 0.01).astype(np.float32),
                    dict(d, prior=0.5), d["play"], no_bo)
    rows.append(dict(gid=gid, variant="decoder_on_provider", ballout="off", mask="-",
                     **score(d, pred_s, d["play"])))
    for vname, dkey, lag in VARIANTS:
        pv = p_ball_of(d, lag)
        pf = d["p_free"]
        for bo_name, bo in (("on", d["ball_out"]), ("off", no_bo)):
            for mname, vis in masks.items():
                if mname == "native" and bo_name == "off":
                    continue
                pt = np.where(vis & d["native"], pv, pf)
                pred = decode(pt, d["pdead"][dkey], d, vis, bo)
                rows.append(dict(gid=gid, variant=vname, ballout=bo_name, mask=mname, **score(d, pred, vis)))
                if vname in ("v4", "v6"):
                    preds[f"{vname}__{bo_name}__{mname}"] = pred.astype(np.int8)
        log(f"  {vname} done")
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    log(f"{gid} done in {time.time() - t0:.0f}s, peak RSS so far {rss:.0f} MB")
    return dict(gid=gid, poss_pm_prov=prov["poss_pm"], pctD_prov=prov["pctD"], leak=leak_share,
                leak_frames=float(np.mean([leak[k] for k in DONOR_NAMES])))


def donor_mean(df):
    cols = [c for c in df.columns if c not in ("gid", "variant", "ballout", "mask")]
    sub = df[df["mask"].str.startswith("donor")]
    mean = sub.groupby(["gid", "variant", "ballout"], as_index=False)[cols].mean()
    mean["mask"] = "donor_mean"
    return pd.concat([df, mean], ignore_index=True)


def report(df, prov):
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 40)
    dm = df[df["mask"] == "donor_mean"]
    main = dm[(dm["ballout"] == "on") & dm["variant"].isin(["v4", "v6"])]
    log("\n--- per match, donor mean, ball_out on (v4 and v6) ---")
    cols = ["sf1", "mf1", "poss_pm", "pctD", "ep_f1", "lag_med", "lag_gt15", "rec_lt2", "rec_2to5", "rec_ge5"]
    per = main[["gid", "variant"] + cols].copy()
    print(per.round(3).to_string(index=False), flush=True)
    base = dm[(dm["variant"] == "v4") & (dm["ballout"] == "on")].set_index("gid")["sf1"]
    v6d = dm[(dm["variant"] == "v6") & (dm["ballout"] == "on")].set_index("gid")["sf1"]
    print("v6 - v4 spellF1 per match:", {g: round(float(v6d[g] - base[g]), 4) for g in base.index}, flush=True)
    print("provider per match:", pd.DataFrame(prov).round(3).to_string(index=False), flush=True)
    print("\n--- mean over 7 matches (donor mean; native = diagnostic, LEAKY) ---", flush=True)
    summ = []
    for (v, b), g in dm[dm["variant"].isin([x[0] for x in VARIANTS])].groupby(["variant", "ballout"]):
        summ.append(dict(variant=v, ballout=b, sf1=g["sf1"].mean(), mf1=g["mf1"].mean(), ep_f1=g["ep_f1"].mean(),
                         poss_pm=g["poss_pm"].mean(), pctD=g["pctD"].mean(), lag_med=g["lag_med"].median(),
                         lag_gt15=g["lag_gt15"].mean(), rec_lt2=g["rec_lt2"].mean(), rec_2to5=g["rec_2to5"].mean(),
                         rec_ge5=g["rec_ge5"].mean()))
    nat = df[(df["mask"] == "native")]
    for (v, b), g in nat.groupby(["variant", "ballout"]):
        summ.append(dict(variant=v + " [native, LEAKY]", ballout=b, sf1=g["sf1"].mean(), mf1=g["mf1"].mean(),
                         ep_f1=g["ep_f1"].mean(), poss_pm=g["poss_pm"].mean(), pctD=g["pctD"].mean(),
                         lag_med=g["lag_med"].median(), lag_gt15=g["lag_gt15"].mean(),
                         rec_lt2=g["rec_lt2"].mean(), rec_2to5=g["rec_2to5"].mean(), rec_ge5=g["rec_ge5"].mean()))
    print(pd.DataFrame(summ).round(3).to_string(index=False), flush=True)
    print("\n--- wins/losses vs v4 over 7 matches (donor mean, ball_out on / off) ---", flush=True)
    for b in ("on", "off"):
        ref = dm[(dm["variant"] == "v4") & (dm["ballout"] == b)].set_index("gid")
        for v in ("D_w8", "Lag_mid", "v6"):
            cur = dm[(dm["variant"] == v) & (dm["ballout"] == b)].set_index("gid")
            d_sf = cur["sf1"] - ref["sf1"]
            d_mf = cur["mf1"] - ref["mf1"]
            print(f"ball_out {b:>3} {v:<8} dSF1 {d_sf.mean():+.4f} W/L {int((d_sf > 1e-9).sum())}/"
                  f"{int((d_sf < -1e-9).sum())} | dMF1 {d_mf.mean():+.4f} W/L {int((d_mf > 1e-9).sum())}/"
                  f"{int((d_mf < -1e-9).sum())}", flush=True)
    sanity = df[df["variant"].isin(["provider_filled", "decoder_on_provider"])]
    print("\nsanity:", sanity.groupby("variant")["sf1"].agg(["min", "max"]).round(4).to_dict(), flush=True)


def main():
    os.makedirs(OUT, exist_ok=True)
    bv, _ = barath_inputs()
    bv = np.asarray(bv, bool)
    log(f"BAR-ATH pattern length {len(bv)}, ball-visible share {bv.mean():.1%} (aggregate only)")
    rows, prov, all_gids = [], [], dfl_lib.MATCHES
    for gid in all_gids:
        preds = {}
        prov.append(process(gid, bv, rows, preds))
        np.savez_compressed(os.path.join(OUT, f"pred_{gid}.npz"), **preds)
        df = donor_mean(pd.DataFrame(rows))
        df.to_csv(os.path.join(OUT, "judge.csv"), index=False)
    df = donor_mean(pd.DataFrame(rows))
    df.to_csv(os.path.join(OUT, "judge.csv"), index=False)
    report(df, prov)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    log(f"total runtime {time.time() - T0:.0f}s, peak RSS {rss:.0f} MB")


if __name__ == "__main__":
    main()
