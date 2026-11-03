"""KI2b (part 2): end-to-end spellF1 on the 7 DFL matches for the four conditions of the preregistered design.

  R      role imputation (ki2b_roles.impute_roles) on the standard degradation (truncate_like, seed 1000+i)
  a_sim  no imputation, on the sim-corrupted degradation (ki2b_roles.sim_corrupt, seed 7000+i)
  R_sim  role imputation on the sim-corrupted degradation
  A_sim  method A of ki2_impute (build_context / quantities) on the sim-corrupted degradation, as is

The reference rows a (no imputation, standard) and A (method A, standard) are read from the existing CSVs.
Each condition runs exp068_dfl_degraded.match() unchanged (its truncate_like call is replaced by the condition's
array; for the sim conditions the packing/base_signals team array is the widened one, via a proxy game).
Then the LOMO v7deg emission models are retrained on the condition's own features, and the exp068 judge
(4 donor masks) is run. Position error of R and R_sim on truth-hidden players is computed inside match()
(oracle one-to-one matching of imputed roles to the truth-hidden players of the same team and frame; only
for scoring).

    OMP_NUM_THREADS=2 uv run python scripts/explore/ki2b_judge.py match R J03WMX
    OMP_NUM_THREADS=2 uv run python scripts/explore/ki2b_judge.py lomo R J03WMX
    OMP_NUM_THREADS=2 uv run python scripts/explore/ki2b_judge.py judge R J03WMX
    OMP_NUM_THREADS=2 uv run python scripts/explore/ki2b_judge.py report
Outputs in out/explore/ki2b/<COND>/. Only aggregates are printed.
"""
import dataclasses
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
from scipy.optimize import linear_sum_assignment  # noqa: E402

import dfl_lib  # noqa: E402
import exp068_dfl_degraded as e68  # noqa: E402
import exp068_dfl_judge as j68  # noqa: E402
import ki2_impute as k2  # noqa: E402
import ki2b_roles as kr  # noqa: E402
kr.CAP = 14  # exp057_dfl_inputs.CAP, compact_team limit
from exp057_dfl_judge import decode, donor_masks, load_match, score  # noqa: E402
from exp026_v5 import barath_inputs, logit, sig  # noqa: E402

GIDS = dfl_lib.MATCHES
OUT = os.path.join(ROOT, "out", "explore", "ki2b")
KI1_CSV = os.path.join(ROOT, "out", "explore", "ki1", "judge.csv")
KI2_CSV = os.path.join(ROOT, "out", "explore", "ki2", "judge_ki2.csv")
CONDS = ("R", "a_sim", "R_sim", "A_sim")
SIM_CONDS = ("a_sim", "R_sim", "A_sim")
T0 = time.time()
CUR = {"team": None}
_orig_load = dfl_lib.load_game
_orig_truncate = e68.truncate_like


def log(msg):
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def peak_rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def cdir(cond):
    return os.path.join(OUT, cond)


class _ProxyGame:
    """Game with the team array replaced (sim conditions widen the columns to 2 x S)."""

    def __init__(self, g):
        self._g = g

    def __getattr__(self, name):
        if name == "team" and CUR["team"] is not None:
            return CUR["team"]
        return getattr(self._g, name)


def _load_game_proxy(gid):
    return _ProxyGame(_orig_load(gid))


def _oracle_errors(out, imp, team_out, truth, hidden, team_orig):
    """One-to-one matching of imputed role positions to truth-hidden players, per team and frame (scoring only)."""
    errs, n_imp, n_hid, n_match = [], 0, 0, 0
    frames = np.flatnonzero(imp.any(1) & hidden.any(1))
    n_imp = int(imp.sum())
    for t in frames:
        for k in (0, 1):
            cI = np.flatnonzero(imp[t] & (team_out == k))
            hJ = np.flatnonzero(hidden[t] & (team_orig == k))
            n_hid += len(hJ)
            if len(cI) == 0 or len(hJ) == 0:
                continue
            A = out[t, cI].astype(np.float64)
            B = truth[t, hJ].astype(np.float64)
            cost = np.linalg.norm(A[:, None, :] - B[None, :, :], axis=2)
            r, c = linear_sum_assignment(cost)
            errs.append(cost[r, c])
            n_match += len(r)
    n_hid_all = int(hidden.sum())
    e = np.concatenate(errs) if errs else np.zeros(0)
    return e, dict(n_imp=n_imp, n_hidden=n_hid_all, n_matched=n_match)


def injected(cond, gid, i):
    """Replacement for deadlib.truncate_like inside exp068 match(): returns the condition's array."""
    def inject(xy, counts, block=250, rng=None):
        base = _orig_truncate(xy, counts, block=block, rng=rng)  # standard degradation, seed 1000+i
        g = _orig_load(gid)
        pitch = tuple(float(v) for v in g.info["pitch"])
        team = np.asarray(g.team).astype(np.int8)
        period = np.asarray(g.period)
        S = base.shape[1]
        if cond in SIM_CONDS:
            sim = kr.sim_corrupt(base, team, seed=7000 + i)
            arr, team_used, origin = sim["xy"], sim["team"], sim["origin"]
            CUR["team"] = team_used
            stats = sim["stats"]
            vis_id = kr.visible_identity(arr, origin, S)
        else:
            arr, team_used, stats = base, team, {}
            CUR["team"] = None
            vis_id = np.isfinite(base[..., 0])
        if cond in ("R", "R_sim"):
            out, imp, info = kr.impute_roles(arr, team_used, period, pitch)
            n_fin = np.isfinite(out[..., 0])
            for k in (0, 1):
                cols = np.flatnonzero(team_used == k)[:kr.ROLES]
                assert np.all(n_fin[:, cols].sum(1) == kr.ROLES), "R must give 11 per team per frame"
            play = np.isin(period, (1, 2))
            hidden = np.isfinite(xy[..., 0]) & (~vis_id) & play[:, None]
            e, cnt = _oracle_errors(out, imp, team_used, xy, hidden, team)
            np.savez_compressed(os.path.join(cdir(cond), f"perr_{gid}.npz"), err=e.astype(np.float32), **cnt)
            log(f"{cond} {gid}: imputed roles {cnt['n_imp']}, truth-hidden on-pitch {cnt['n_hidden']}, "
                f"matched {cnt['n_matched']}, median {np.median(e) if len(e) else np.nan:.2f} m, "
                f"p90 {np.percentile(e, 90) if len(e) else np.nan:.2f} m, info {info['imputed_roles']}")
        elif cond == "A_sim":
            ctx = k2.build_context(arr, team_used, period)
            q = k2.quantities(ctx, ctx["t"], ctx["j"])
            out = arr.copy()
            out[ctx["t"], ctx["j"]] = q["A"].astype(np.float32)
            fin = np.isfinite(arr[..., 0])
            assert np.array_equal(out[fin], arr[fin]), "A changed observed positions"
            # packing cap (compact_team, 14 columns per team): method A fills every column's span, so after
            # fragmentation a team can exceed 14. Drop the imputed cells of the highest columns until <= 14;
            # observed positions are never removed. Deviation, counted and logged.
            imp_m = np.zeros(arr.shape[:2], bool)
            imp_m[ctx["t"], ctx["j"]] = True
            removed, frames_hit = 0, 0
            for k in (0, 1):
                cols = np.flatnonzero(team_used == k)
                cnt = np.isfinite(out[:, cols, 0]).sum(1)
                for t in np.flatnonzero(cnt > kr.CAP):
                    excess = int(cnt[t] - kr.CAP)
                    cand = cols[imp_m[t, cols]][::-1][:excess]
                    out[t, cand] = np.nan
                    removed += len(cand)
                    frames_hit += 1
            log(f"A_sim {gid}: packing cap removed {removed} imputed cells in {frames_hit} team-frames")
        else:
            out = arr
        if cond in SIM_CONDS:
            s = {k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in stats.items()}
            with open(os.path.join(cdir(cond), f"simstats_{gid}.json"), "w") as fh:
                json.dump(s, fh)
            log(f"{cond} {gid}: sim {s}")
        log(f"{cond} {gid}: injected array {out.shape}, visible per frame mean {np.isfinite(out[..., 0]).sum(1).mean():.2f}")
        return out
    return inject


def match_stage(cond, gid):
    os.makedirs(cdir(cond), exist_ok=True)
    i = GIDS.index(gid)
    e68.OUT = cdir(cond)
    dfl_lib.load_game = _load_game_proxy
    e68.truncate_like = injected(cond, gid, i)
    try:
        e68.match(gid)
    finally:
        e68.truncate_like = _orig_truncate
        dfl_lib.load_game = _orig_load
        CUR["team"] = None
    gc.collect()


def lomo_stage(cond, gid):
    path = os.path.join(cdir(cond), f"lomo_{gid}.npz")
    if os.path.exists(path):
        log(f"{cond} {gid}: lomo cached, skip")
        return
    t0 = time.time()
    e68.OUT = cdir(cond)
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
    np.savez_compressed(path, prior_train=np.float32(prior), p_free_v7deg=p_free, p_ball_v7deg=p_ball)
    log(f"{cond} {gid}: lomo on {len(tr)} matches ({n_free} free, {n_ball} ball rows) in "
        f"{time.time() - t0:.0f}s, peak RSS {peak_rss():.0f} MB")


def judge_stage(cond, gid):
    path = os.path.join(cdir(cond), f"judge_{gid}.json")
    if os.path.exists(path):
        log(f"{cond} {gid}: judge cached, skip")
        return
    d = load_match(gid)
    pr = np.load(os.path.join(cdir(cond), f"probs_{gid}.npz"))
    pdz = np.load(os.path.join(cdir(cond), f"pdead_{gid}.npz"))
    z = np.load(os.path.join(cdir(cond), f"lomo_{gid}.npz"))
    d.update(p_free=pr["p_free"], p_base=pr["p_ball_base"], p_mid=pr["p_ball_mid"], prior=float(pr["prior"]),
             pdead={"w32": pdz["p_dead_w32"], "w8": pdz["p_dead_w8"]})
    prior_tr = float(z["prior_train"])
    pf = z["p_free_v7deg"]
    pv = sig(logit(z["p_ball_v7deg"]) + logit(pf) - logit(prior_tr))
    dd = dict(d, prior=prior_tr)
    bv = np.asarray(barath_inputs()[0], bool)
    rows = []
    for mname, vis in donor_masks(d["play"], bv).items():
        pt = np.where(vis & d["native"], pv, pf)
        pred = decode(pt, d["pdead"]["w8"], dd, vis, d["ball_out"])
        rows.append(dict(gid=gid, cond=cond, mask=mname, **score(d, pred, vis)))
    summary = dict(gid=gid, cond=cond, rows=[{k: (float(v) if isinstance(v, (float, np.floating, int, np.integer)) else v)
                                              for k, v in r.items()} for r in rows])
    with open(path, "w") as fh:
        json.dump(summary, fh)
    log(f"{cond} {gid}: donor-mean sf1 {np.mean([r['sf1'] for r in rows]):.4f}")


def report_stage():
    recs = ["sf1", "mf1", "poss_pm", "rec_lt2", "rec_2to5", "rec_ge5"]
    frames = {}
    for cond in CONDS:
        rows = []
        for gid in GIDS:
            p = os.path.join(cdir(cond), f"judge_{gid}.json")
            if not os.path.exists(p):
                raise SystemExit(f"missing {p}")
            with open(p) as fh:
                rows.extend(json.load(fh)["rows"])
        df = pd.DataFrame(rows)
        cols = [c for c in df.columns if c not in ("gid", "cond", "mask")]
        frames[cond] = df.groupby("gid", as_index=False)[cols].mean().set_index("gid").loc[GIDS]
        frames[cond].to_csv(os.path.join(OUT, f"judge_{cond}.csv"))
    ki1 = pd.read_csv(KI1_CSV)
    ki1 = ki1[(ki1["mask"] == "donor_mean") & (ki1["condition"] == "a")].set_index("gid").loc[GIDS]
    ki2 = pd.read_csv(KI2_CSV)
    ki2 = ki2[ki2["method"] == "A"].set_index("gid").loc[GIDS]
    ref = {"a": ki1, "A": ki2}
    pd.set_option("display.width", 250)
    table = pd.DataFrame({"a": ki1["sf1"], "A": ki2["sf1"]})
    for cond in CONDS:
        table[cond] = frames[cond]["sf1"]
    print("per-match spellF1 (donor mean over 4 masks):")
    print(table.round(4).to_string())
    summary = {}
    comp = [("R", "A"), ("R_sim", "a_sim"), ("A_sim", "a_sim"), ("R_sim", "A_sim"), ("R", "a_sim")]
    base_map = {"R": "a", "a_sim": None, "R_sim": "a_sim", "A_sim": "a_sim"}
    for cond in CONDS:
        if cond == "R":
            ref_vals = ki1["sf1"]
        elif cond == "a_sim":
            continue
        else:
            ref_vals = frames["a_sim"]["sf1"]
        d_ = frames[cond]["sf1"] - ref_vals
        summary[cond] = dict(mean=float(frames[cond]["sf1"].mean()), delta_vs=("a" if cond == "R" else "a_sim"),
                             delta=float(d_.mean()), wins=int((d_ > 1e-9).sum()), losses=int((d_ < -1e-9).sum()))
    summary["R_vs_A_standard"] = dict(delta=float((frames["R"]["sf1"] - ki2["sf1"]).mean()),
                                      wins=int(((frames["R"]["sf1"] - ki2["sf1"]) > 1e-9).sum()),
                                      losses=int(((frames["R"]["sf1"] - ki2["sf1"]) < -1e-9).sum()))
    summary["A_sim_vs_R_sim"] = dict(delta=float((frames["A_sim"]["sf1"] - frames["R_sim"]["sf1"]).mean()))
    a_means = {"a": float(ki1["sf1"].mean()), "A": float(ki2["sf1"].mean())}
    print("\nmeans:", {**a_means, **{c: round(float(frames[c]["sf1"].mean()), 4) for c in CONDS}})
    for cond in CONDS:
        m = frames[cond][recs].mean()
        print(f"{cond:>6}: " + " ".join(f"{r}={m[r]:.4f}" for r in recs))
    for name, df in (("a", ki1), ("A", ki2)):
        m = df[recs].mean()
        print(f"{name:>6}: " + " ".join(f"{r}={m[r]:.4f}" for r in recs))
    print("\nsummary:", json.dumps(summary, indent=1))
    print("\nposition error (m), oracle-matched imputed roles vs truth-hidden players:")
    for cond in ("R", "R_sim"):
        errs, nh, ni, nm = [], 0, 0, 0
        for gid in GIDS:
            z = np.load(os.path.join(cdir(cond), f"perr_{gid}.npz"))
            errs.append(z["err"])
            nh += int(z["n_hidden"]); ni += int(z["n_imp"]); nm += int(z["n_matched"])
        e = np.concatenate(errs)
        print(f"  {cond}: median {np.median(e):.2f}, p90 {np.percentile(e, 90):.2f}; "
              f"truth-hidden on-pitch player-frames {nh}, imputed roles {ni}, matched {nm}")
    print(f"peak RSS {peak_rss():.0f} MB, wall {time.time() - T0:.0f}s")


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
