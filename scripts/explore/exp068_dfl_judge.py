"""exp-068 (part C): v6 vs v7 on the 7 DFL matches with players degraded like BAR-ATH.

All inputs come from scripts/explore/exp068_dfl_degraded.py (out/explore/exp068/dfl/): features, v6-style
within-match pseudo-label emissions and p_dead built on `truncate_like` players; v7 emissions trained on
CLEAN DFL features (v7clean, the exp-067 submission models) or on DEGRADED ones (v7deg), leave one match
out. Same judge as exp-057/059 (4 BAR-ATH donor masks, decode_cfg T 0.85, provider labels).
    OMP_NUM_THREADS=2 uv run python scripts/explore/exp068_dfl_judge.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import dfl_lib  # noqa: E402
from exp026_v5 import barath_inputs, logit, sig  # noqa: E402
from exp057_dfl_judge import decode, donor_masks, load_match, score  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEG = os.path.join(ROOT, "out", "explore", "exp068", "dfl")
OUT = os.path.join(ROOT, "out", "explore", "exp068")


def degraded_match(gid):
    """exp-057 reference arrays (labels, ball, periods) with every player-derived input replaced."""
    d = load_match(gid)
    pr = np.load(os.path.join(DEG, f"probs_{gid}.npz"))
    pdz = np.load(os.path.join(DEG, f"pdead_{gid}.npz"))
    d.update(p_free=pr["p_free"], p_base=pr["p_ball_base"], p_mid=pr["p_ball_mid"], prior=float(pr["prior"]),
             pdead={"w32": pdz["p_dead_w32"], "w8": pdz["p_dead_w8"]})
    return d, np.load(os.path.join(DEG, f"lomo_{gid}.npz"))


def variants(d, z):
    """(team emission when the ball is visible, free emission, prior) per variant, as exp059.variant_inputs."""
    lb6 = 0.5 * logit(d["p_base"]) + 0.5 * logit(d["p_mid"])
    prior_tr = float(z["prior_train"])
    out = {"v6deg": (sig(lb6 + logit(d["p_free"]) - logit(d["prior"])), d["p_free"], d["prior"])}
    for k in ("v7clean", "v7deg"):
        pf, pb = z[f"p_free_{k}"], z[f"p_ball_{k}"]
        out[k] = (sig(logit(pb) + logit(pf) - logit(prior_tr)), pf, prior_tr)
    return out


def main():
    bv = np.asarray(barath_inputs()[0], bool)
    rows = []
    for gid in dfl_lib.MATCHES:
        d, z = degraded_match(gid)
        masks = donor_masks(d["play"], bv)
        for vname, (pv, pf, prior) in variants(d, z).items():
            dd = dict(d, prior=prior)
            for mname, vis in masks.items():
                pt = np.where(vis & d["native"], pv, pf)
                pred = decode(pt, d["pdead"]["w8"], dd, vis, d["ball_out"])
                rows.append(dict(gid=gid, variant=vname, mask=mname, **score(d, pred, vis)))
        print(f"{gid} done", flush=True)
    df = pd.DataFrame(rows)
    cols = [c for c in df.columns if c not in ("gid", "variant", "mask")]
    dm = df.groupby(["gid", "variant"], as_index=False)[cols].mean()
    os.makedirs(OUT, exist_ok=True)
    dm.to_csv(os.path.join(OUT, "dfl_judge.csv"), index=False)
    wide = dm.pivot(index="gid", columns="variant", values="sf1")
    for k in ("v7clean", "v7deg"):
        wide[f"d_{k}"] = wide[k] - wide["v6deg"]
    print(wide.round(4).to_string())
    print(dm.groupby("variant")[["sf1", "mf1", "poss_pm", "rec_lt2", "rec_2to5", "rec_ge5"]].mean().round(4).to_string())
    for k in ("v7clean", "v7deg"):
        d_ = wide[f"d_{k}"]
        print(f"{k}: mean delta {d_.mean():+.4f}, wins/losses {int((d_ > 0).sum())}/{int((d_ < 0).sum())}")


if __name__ == "__main__":
    main()
