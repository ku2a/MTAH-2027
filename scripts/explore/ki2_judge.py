"""KI2 (part 2): end-to-end effect of the imputed players on spellF1 (DFL, 7 matches).

For each method M in {A, B} (imputers of ki2_impute.py, cross-fitted per match):
  match M GID   rebuild the exp-068 degraded inputs for GID (features, v6-style pseudo-label emissions, p_dead)
                from the IMPUTED degraded array. exp068_dfl_degraded.match() is called unchanged; only its
                truncate_like step is replaced by the same call (seed 1000+i) followed by the imputed array
                (checked: finite values of the degraded array are untouched).
  lomo M GID    v7deg LOMO emission models (exp068 fit_models, train_block, seeds and hyperparameters) trained on
                the IMPUTED features of the other 6 matches, applied to the imputed features of GID.
  judge M GID   exp068 judge (4 BAR-ATH donor masks, p_dead w8, decode_cfg T 0.85) on GID.
  report        per-match table against (a) = degraded, no imputation, and (b) = ceiling (all players),
                both read from out/explore/ki1/judge.csv (donor_mean rows).

    OMP_NUM_THREADS=2 uv run python scripts/explore/ki2_judge.py match A J03WMX
    OMP_NUM_THREADS=2 uv run python scripts/explore/ki2_judge.py lomo A J03WMX
    OMP_NUM_THREADS=2 uv run python scripts/explore/ki2_judge.py judge A J03WMX
    OMP_NUM_THREADS=2 uv run python scripts/explore/ki2_judge.py report
Caveat: the imputed features of a training match come from an imputer that was fitted with that match's
positions among its training rows (positions only, never its labels).
Only aggregates are printed.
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
import ki2_impute as k2  # noqa: E402
from exp057_dfl_judge import decode, donor_masks, load_match, score  # noqa: E402
from exp026_v5 import barath_inputs, logit, sig  # noqa: E402

GIDS = dfl_lib.MATCHES
OUT = k2.OUT
KI1_CSV = os.path.join(ROOT, "out", "explore", "ki1", "judge.csv")
EXP068_CSV = os.path.join(ROOT, "out", "explore", "exp068", "dfl_judge.csv")
METHODS = ("A", "B")
T0 = time.time()
_CUR = {}


def log(msg):
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def peak_rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def mdir(method):
    return os.path.join(OUT, method)


def _injected_truncate(xy, counts, block=250, rng=None):
    """Replacement for deadlib.truncate_like inside exp068 match(): same degradation, then imputed NaNs."""
    xy_d = _orig_truncate(xy, counts, block=block, rng=rng)
    imp = np.load(_CUR["imp_path"])
    if imp.shape != xy_d.shape:
        raise ValueError("imputed array shape differs from the degraded array")
    fin = np.isfinite(xy_d[..., 0])
    if not np.array_equal(imp[fin], xy_d[fin].astype(np.float32)):
        raise ValueError("imputed array changed observed positions")
    log(f"injected imputed array: {int(np.isfinite(imp[..., 0]).sum() - fin.sum())} player-frames filled")
    return imp


_orig_truncate = e68.truncate_like


def match_stage(method, gid):
    os.makedirs(mdir(method), exist_ok=True)
    e68.OUT = mdir(method)
    _CUR["imp_path"] = os.path.join(k2.IMP_DIR, f"{method}_{gid}.npy")
    e68.truncate_like = _injected_truncate
    try:
        e68.match(gid)
    finally:
        e68.truncate_like = _orig_truncate
    gc.collect()


def lomo_stage(method, gid):
    path = os.path.join(mdir(method), f"lomo_{gid}.npz")
    if os.path.exists(path):
        log(f"{method} {gid}: lomo cached, skip")
        return
    t0 = time.time()
    e68.OUT = mdir(method)
    tr = [o for o in GIDS if o != gid]
    S = e68.stack([e68.train_block(o, "deg") for o in tr])
    prior = S["prior"]
    cf, cb = e68.fit_models(S)
    n_free, n_ball = len(S["yf"]), len(S["yb"])
    del S
    gc.collect()
    Xf, Xb = e68.load_feats(gid, "deg")
    p_free = e68.predict(cf, Xf)
    p_ball = e68.predict(cb, Xb)
    # keys as exp068 (v7deg), so exp068_dfl_judge.variants() can be reused unchanged
    np.savez_compressed(path, prior_train=np.float32(prior), p_free_v7deg=p_free, p_ball_v7deg=p_ball)
    log(f"{method} {gid}: lomo on {len(tr)} matches ({n_free} free, {n_ball} ball rows) done in "
        f"{time.time() - t0:.0f}s, peak RSS {peak_rss():.0f} MB")


def judge_stage(method, gid):
    path = os.path.join(mdir(method), f"judge_{gid}.json")
    if os.path.exists(path):
        log(f"{method} {gid}: judge cached, skip")
        return
    d = load_match(gid)  # reference arrays (labels, ball, periods, native, ball_out); its features are not used
    pr = np.load(os.path.join(mdir(method), f"probs_{gid}.npz"))
    pdz = np.load(os.path.join(mdir(method), f"pdead_{gid}.npz"))
    z = np.load(os.path.join(mdir(method), f"lomo_{gid}.npz"))
    dm = dict(d, p_free=pr["p_free"], p_base=pr["p_ball_base"], p_mid=pr["p_ball_mid"],
              prior=float(pr["prior"]), pdead={"w32": pdz["p_dead_w32"], "w8": pdz["p_dead_w8"]})
    # v7deg emission, same formula as exp068_dfl_judge.variants (which also needs the v7clean keys)
    prior_tr = float(z["prior_train"])
    pf = z["p_free_v7deg"]
    pv = sig(logit(z["p_ball_v7deg"]) + logit(pf) - logit(prior_tr))
    prior = prior_tr
    dd = dict(dm, prior=prior)
    bv = np.asarray(barath_inputs()[0], bool)
    rows = []
    for mname, vis in donor_masks(d["play"], bv).items():
        pt = np.where(vis & d["native"], pv, pf)
        pred = decode(pt, dm["pdead"]["w8"], dd, vis, d["ball_out"])
        rows.append(dict(gid=gid, method=method, mask=mname, **score(d, pred, vis)))
    summary = dict(gid=gid, method=method, rows=[{k: (float(v) if isinstance(v, (float, np.floating, int, np.integer)) else v)
                                                   for k, v in r.items()} for r in rows])
    with open(path, "w") as fh:
        json.dump(summary, fh)
    sf = np.mean([r["sf1"] for r in rows])
    log(f"{method} {gid}: donor-mean sf1 {sf:.4f}")


def report_stage():
    rows = []
    for m in METHODS:
        for gid in GIDS:
            p = os.path.join(mdir(m), f"judge_{gid}.json")
            if not os.path.exists(p):
                raise SystemExit(f"missing {p}")
            with open(p) as fh:
                rows.extend(json.load(fh)["rows"])
    df = pd.DataFrame(rows)
    cols = [c for c in df.columns if c not in ("gid", "method", "mask")]
    dm = df.groupby(["gid", "method"], as_index=False)[cols].mean()
    dm.to_csv(os.path.join(OUT, "judge_ki2.csv"), index=False)

    ki1 = pd.read_csv(KI1_CSV)
    ki1 = ki1[ki1["mask"] == "donor_mean"]
    a = ki1[ki1["condition"] == "a"].set_index("gid")
    b = ki1[ki1["condition"] == "b"].set_index("gid")
    ref68 = pd.read_csv(EXP068_CSV)
    ref68 = ref68[ref68["variant"] == "v7deg"].set_index("gid")
    print(f"sanity: exp068 v7deg (csv) vs ki1 condition a, max |diff| per match: "
          f"{float(np.max(np.abs(ref68.loc[GIDS, 'sf1'] - a.loc[GIDS, 'sf1']))):.5f}")

    pd.set_option("display.width", 250)
    summary = {}
    for m in METHODS:
        w = dm[dm["method"] == m].set_index("gid").loc[GIDS]
        tab = pd.DataFrame({"a": a.loc[GIDS, "sf1"], m: w["sf1"], "b": b.loc[GIDS, "sf1"]})
        tab[f"d_{m}"] = tab[m] - tab["a"]
        tab["frac_ceiling"] = tab[f"d_{m}"] / (tab["b"] - tab["a"])
        print(f"\n=== method {m}: spellF1 per match (donor mean) ===")
        print(tab.round(4).to_string())
        d_ = tab[f"d_{m}"]
        wins = int((d_ > 1e-9).sum())
        losses = int((d_ < -1e-9).sum())
        mean_a, mean_m, mean_b = tab["a"].mean(), tab[m].mean(), tab["b"].mean()
        frac = (mean_m - mean_a) / (mean_b - mean_a)
        print(f"mean a {mean_a:.4f} | {m} {mean_m:.4f} | b {mean_b:.4f} | mean gain {mean_m - mean_a:+.4f} "
              f"| W/L {wins}/{losses} | fraction of ceiling recovered {frac:.1%}")
        recs = ["poss_pm", "rec_lt2", "rec_2to5", "rec_ge5", "sf1", "mf1"]
        mm = pd.DataFrame({"a": a.loc[GIDS, recs].mean(), m: w[recs].mean(), "b": b.loc[GIDS, recs].mean()})
        print("means over matches:")
        print(mm.round(4).to_string())
        summary[m] = dict(gain=float(mean_m - mean_a), wins=wins, losses=losses, frac=float(frac))
    print(f"\nwall {time.time() - T0:.0f}s, peak RSS {peak_rss():.0f} MB")
    print("summary:", json.dumps(summary))


def main(argv):
    if not argv:
        raise SystemExit(__doc__)
    cmd = argv[0]
    if cmd == "match":
        match_stage(argv[1], argv[2])
    elif cmd == "lomo":
        lomo_stage(argv[1], argv[2])
    elif cmd == "judge":
        judge_stage(argv[1], argv[2])
    elif cmd == "report":
        report_stage()
    else:
        raise SystemExit(f"unknown stage {cmd}")


if __name__ == "__main__":
    main(sys.argv[1:])
