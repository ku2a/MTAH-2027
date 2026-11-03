"""exp-058: where does v6 lose points on the 7 DFL/IDSSE matches? Oracle decomposition + same-team D audit.

Analysis only: reuses the caches of exp057 (out/explore/exp057/{probs,pdead,ref,pred}_{gid}.npz) and the
judge functions of exp057_dfl_judge.py (load_match, donor_masks, p_ball_of, score, donor_mean).

PART A (XM1): start from v6 (p_dead_w8 + p_ball 0.5/0.5 logit blend) and replace ONE piece with the truth:
  O_dead          p_dead 0.97 on provider-dead frames, 0.03 elsewhere
  O_team          p_team = soft for the true team on provider-alive frames (dead frames keep v6)
  O_team_vis      O_team only where the donor mask is visible
  O_team_gap      O_team only where the donor mask is hidden
  O_dead+O_team   both
  O_restart       first 2 s after each provider dead episode: p_team = soft for the team that restarts
  O_edges         v6 p_dead, but within +-1 s of each provider D episode edge the oracle p_dead
  ppm4.5 / ppm6.0 diagnostic: v6 with poss_per_min 4.5 / 6.0 (not tuning)
  O_team_s0.6 / O_team_s0.95 softness sensitivity of O_team (default soft = 0.8)
Main score = donor mean over the 4 donor masks, ball_out on.

PART B (XG5): every v6 predicted D episode (stored decodes, donor masks, ball_out on) is classified against
the provider labels. Team before / after = nearest H/A label on each side inside the period, skipping X and D.
  kind: same (pred team before == after), diff (different), edge (no team on one side)
  category: FALSE_D (no frame in common with a provider D), CORRECT (both sides match the provider),
            AFTER_WRONG / BEFORE_WRONG (one side wrong), BOTH_WRONG.
Also the provider's own share of same-team D episodes.

    OMP_NUM_THREADS=4 uv run python scripts/explore/exp058_dfl_oracles.py
"""
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts", "explore"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import exp057_dfl_judge as J  # noqa: E402  (sets sys.path for common, rvlib, dfl_lib, ...)
from exp026_v5 import FPS, barath_inputs  # noqa: E402
from exp053_short_spells import decode_cfg  # noqa: E402

pm = J.pm
H, A, D, X = pm.H, pm.A, pm.D, pm.X
OUT = os.path.join(ROOT, "out", "explore", "exp058")
SOFT = 0.8
EDGE = FPS  # +-1 s
RESTART = 2 * FPS
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def runs(mask):
    """(start, end) of each True run (end exclusive)."""
    m = np.concatenate([[False], np.asarray(mask, bool), [False]]).astype(np.int8)
    d = np.diff(m)
    return list(zip(np.flatnonzero(d == 1).tolist(), np.flatnonzero(d == -1).tolist()))


def period_of(periods, i):
    for a, b in periods:
        if a <= i < b:
            return a, b
    return None


def oteam(pt, frames, away, soft):
    out = pt.copy()
    out[frames] = np.where(away[frames], soft, 1.0 - soft)
    return out


def oracle_pieces(d):
    """Truth-derived masks shared by all donors of one match."""
    n, periods = d["n"], d["periods"]
    dead, team = d["dead_gt"], d["gt_fill"]
    alive = d["play"] & ~dead & ((team == H) | (team == A))
    away = team == A
    p_dead_o = np.where(dead, 0.97, 0.03).astype(np.float64)
    edge = np.zeros(n, bool)
    rs_fr = np.zeros(n, bool)
    rs_team = np.full(n, -1, np.int8)
    for s, e in runs(dead):
        for c in (s, e):
            edge[max(c - EDGE, 0):min(c + EDGE, n)] = True
        pb = period_of(periods, s)
        if pb is None:
            continue
        b = pb[1]
        rt = None
        for j in range(e, b):
            if team[j] in (H, A):
                rt = team[j]
                break
        if rt is None:
            continue
        w = np.arange(e, min(e + RESTART, b))
        w = w[~dead[w]]
        rs_fr[w] = True
        rs_team[w] = rt
    p_dead_edge = d["pdead"]["w8"].astype(np.float64).copy()
    p_dead_edge[edge] = p_dead_o[edge]
    return dict(alive=alive, away=away, p_dead_o=p_dead_o, p_dead_edge=p_dead_edge,
                rs_fr=rs_fr, rs_away=rs_team == A, edge=edge)


def main():
    os.makedirs(OUT, exist_ok=True)
    assert (H, A, D, X) == (0, 1, 2, 3)
    bv, _ = barath_inputs()
    bv = np.asarray(bv, bool)
    log(f"BAR-ATH pattern length {len(bv)} (aggregate only)")
    rows, same_rows, prov_rows = [], [], []

    for gid in J.dfl_lib.MATCHES:
        d = J.load_match(gid)
        masks = J.donor_masks(d["play"], bv)
        pv = J.p_ball_of(d, True)
        pf = d["p_free"]
        pc = oracle_pieces(d)
        stored = np.load(os.path.join(J.OUT, f"pred_{gid}.npz"))
        preds = {k: stored[k] for k in stored.files}
        mism = 0
        bo = d["ball_out"]
        for k in J.DONOR_NAMES:
            vis = masks[k]
            base = np.where(vis & d["native"], pv, pf)
            pdv = d["pdead"]["w8"]
            specs = [
                ("v6", base, pdv, 3.0),
                ("O_dead", base, pc["p_dead_o"], 3.0),
                ("O_team", oteam(base, pc["alive"], pc["away"], SOFT), pdv, 3.0),
                ("O_team_s0.6", oteam(base, pc["alive"], pc["away"], 0.6), pdv, 3.0),
                ("O_team_s0.95", oteam(base, pc["alive"], pc["away"], 0.95), pdv, 3.0),
                ("O_team_vis", oteam(base, pc["alive"] & vis, pc["away"], SOFT), pdv, 3.0),
                ("O_team_gap", oteam(base, pc["alive"] & ~vis, pc["away"], SOFT), pdv, 3.0),
                ("O_dead+O_team", oteam(base, pc["alive"], pc["away"], SOFT), pc["p_dead_o"], 3.0),
                ("O_restart", oteam(base, pc["rs_fr"], pc["rs_away"], SOFT), pdv, 3.0),
                ("O_edges", base, pc["p_dead_edge"], 3.0),
                ("ppm4.5", base, pdv, 4.5),
                ("ppm6.0", base, pdv, 6.0),
            ]
            for name, pt, pdead, ppm in specs:
                pred = decode_cfg(pt, pdead, d["prior"], d["periods"], vis, bo, J.TEMP, ppm, 4.0, 1.0)
                if name == "v6":
                    mism += int(not np.array_equal(pred, preds[f"v6__on__{k}"]))
                rows.append(dict(gid=gid, variant=name, ballout="on", mask=k, **J.score(d, pred, vis)))
            log(f"  {gid} {k} done")
        log(f"{gid}: v6 recompute vs stored pred mismatches = {mism} of 4")

        # ---- PART B: classify v6's predicted D episodes (stored decodes)
        codes, periods, play = d["codes"], d["periods"], d["play"]
        prov_d = (codes == D) & play
        prov_runs = runs(prov_d)
        same_p = []
        for s, e in prov_runs:
            pb = period_of(periods, s)
            pb_team = find_team(codes, s - 1, -1, pb[0]) if pb else None
            pa_team = find_team(codes, e, 1, pb[1]) if pb else None
            if pb_team is not None and pa_team is not None:
                same_p.append(pb_team == pa_team)
        prov_rows.append(dict(gid=gid, n_prov_D=len(prov_runs), n_defined=len(same_p),
                              same_team_share=float(np.mean(same_p)) if same_p else np.nan))
        for k in J.DONOR_NAMES:
            pred = preds[f"v6__on__{k}"]
            pred_runs = runs((pred == D) & play)
            for s, e in pred_runs:
                pb = period_of(periods, s)
                if pb is None:
                    continue
                tb = find_team(pred, s - 1, -1, pb[0])
                ta = find_team(pred, e, 1, pb[1])
                if tb is None or ta is None:
                    kind, cat = "edge", "NA"
                else:
                    kind = "same" if tb == ta else "diff"
                    if not np.any(prov_d[s:e]):
                        cat = "FALSE_D"
                    else:
                        qb = find_team(codes, s - 1, -1, pb[0], skip_d=True)
                        qa = find_team(codes, e, 1, pb[1], skip_d=True)
                        ok_b = qb is not None and qb == tb
                        ok_a = qa is not None and qa == ta
                        cat = ("CORRECT" if ok_b and ok_a else "AFTER_WRONG" if ok_b else
                               "BEFORE_WRONG" if ok_a else "BOTH_WRONG")
                same_rows.append(dict(gid=gid, donor=k, kind=kind, category=cat, n_frames=e - s))
        log(f"{gid}: part B done")

    df = J.donor_mean(pd.DataFrame(rows))
    df.to_csv(os.path.join(OUT, "oracles.csv"), index=False)
    report_a(df)

    sd = pd.DataFrame(same_rows)
    prov = pd.DataFrame(prov_rows)
    report_b(sd, prov)
    sd.to_csv(os.path.join(OUT, "same_team_d_episodes.csv"), index=False)
    log(f"total runtime {time.time() - T0:.0f}s")


def find_team(lab, start, step, bound, skip_d=False):
    """Nearest H/A label scanning from `start` in direction `step`, not past `bound` (period edge).
    X is always skipped; D is skipped only when skip_d (provider side)."""
    i = start
    while True:
        if step < 0 and i < bound:
            return None
        if step > 0 and i >= bound:
            return None
        if i < 0 or i >= len(lab):
            return None
        v = lab[i]
        if v in (H, A):
            return int(v)
        if v == D and not skip_d:
            return None
        i += step


def report_a(df):
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    dm = df[df["mask"] == "donor_mean"].copy()
    v6 = dm[dm["variant"] == "v6"].set_index("gid")["sf1"]
    dm["d_sf1"] = dm.apply(lambda r: r["sf1"] - v6[r["gid"]], axis=1)
    order = ["v6", "O_dead", "O_team", "O_team_vis", "O_team_gap", "O_dead+O_team", "O_restart", "O_edges",
             "O_team_s0.6", "O_team_s0.95", "ppm4.5", "ppm6.0"]
    cols = ["sf1", "d_sf1", "poss_pm", "pctD", "ep_f1", "rec_lt2", "rec_2to5", "rec_ge5"]
    g = dm.groupby("variant")
    tab = g[cols].mean().reindex(order).round(4)
    tab["d_sf1_min"] = g["d_sf1"].min().reindex(order).round(4)
    tab["d_sf1_max"] = g["d_sf1"].max().reindex(order).round(4)
    print("\n=== PART A: donor mean over 7 matches (ball_out on) ===", flush=True)
    print(tab.to_string(), flush=True)
    delta = pd.DataFrame({v: (dm[dm["variant"] == v].set_index("gid")["sf1"] - v6)
                          for v in ["O_dead", "O_team", "O_dead+O_team"]}).round(4)
    delta.insert(0, "v6_sf1", v6.round(4))
    print("\nper-match delta vs v6 (spellF1, donor mean):", flush=True)
    print(delta.to_string(), flush=True)


def report_b(sd, prov):
    print("\n=== PART B: v6 predicted D episodes (donor x match, ball_out on) ===", flush=True)
    key = ["gid", "donor"]
    grid = sd.groupby(key + ["kind", "category"]).size().rename("n").reset_index()
    wide = grid.pivot_table(index=key, columns=["kind", "category"], values="n", fill_value=0)
    kinds = wide.T.groupby(level="kind").sum().T           # n per kind (same / diff / edge)
    n_all = kinds.sum(axis=1)
    rows = []
    for kind in ("same", "diff", "edge"):
        if kind not in kinds.columns:
            continue
        for c in sorted(set(wide.columns.get_level_values("category"))):
            if (kind, c) not in wide.columns:
                continue
            n = wide[(kind, c)]
            rows.append(dict(kind=kind, category=c, n_mean=n.mean(),
                             share_in_kind=(n / kinds[kind].replace(0, np.nan)).mean(),
                             share_of_all_D=(n / n_all).mean()))
    out = pd.DataFrame(rows)
    same_share = (kinds["same"] / n_all) if "same" in kinds.columns else pd.Series(0.0, index=n_all.index)
    print(f"predicted D episodes per donor-match: mean {n_all.mean():.1f}", flush=True)
    print(f"same-team share of predicted D (mean over donors x matches): {same_share.mean():.3f}", flush=True)
    print(out.round(3).to_string(index=False), flush=True)
    print("\nprovider D episodes (per match):", flush=True)
    print(prov.round(3).to_string(index=False), flush=True)
    print(f"provider same-team share of D, mean over matches: {prov['same_team_share'].mean():.3f}; "
          f"pooled: {(prov['same_team_share'] * prov['n_defined']).sum() / prov['n_defined'].sum():.3f}",
          flush=True)
    out.to_csv(os.path.join(OUT, "same_team_d.csv"), index=False)
    prov.to_csv(os.path.join(OUT, "provider_d_episodes.csv"), index=False)


if __name__ == "__main__":
    main()
