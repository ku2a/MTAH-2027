"""KI2c: method A (ki2_impute) followed by the preregistered cap "A-cap11", evaluated with the exp-076 pipeline.

A-cap11 (per team and per frame, applied after method A; observed positions are never touched):
  1. count[t, team] = observed (finite, non-imputed) positions of the team's columns at frame t.
  2. Every imputed cell belongs to a hidden span = (column j, last observed frame p, next observed frame q) of
     method A (gap length = q - p frames). Spans are processed in increasing gap length (ties: start frame, column;
     deterministic, so the per-cell tie "time to the nearest observation" is NOT applied between equal-gap spans).
  3. A span whose frames all have count < 11 is kept whole (count += 1 on each frame). Otherwise it is clipped:
     only the frames with count < 11 at that moment are kept. Frames with count >= 11 (e.g. observed >= 11) get
     no imputed cell of that span; dropped cells are set back to NaN.
Result: observed + kept imputed <= max(11, observed) per team and frame.
Conditions (outputs in out/explore/ki2c/<COND>/): Acap_sim (sim arrays, seed 7000+i), Acap_std (standard arrays).

    OMP_NUM_THREADS=2 uv run python scripts/explore/ki2c_cap.py match Acap_sim J03WMX
    ... lomo / judge COND GID ;  ... report
Aggregates only.
"""
import gc
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts", "explore"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import ki2b_judge as kj  # noqa: E402
import ki2_impute as k2  # noqa: E402
import ki2b_roles as kr  # noqa: E402

GIDS = kj.GIDS
OUT = os.path.join(ROOT, "out", "explore", "ki2c")
kj.OUT = OUT
CONDS = ("Acap_sim", "Acap_std")
TARGET = 11
log = kj.log


def apply_cap(arr, ctx, team_used):
    """Returns (out, keep_mask over ctx cells). See module docstring."""
    t, j, pv, nx = ctx["t"], ctx["j"], ctx["pv"], ctx["nx"]
    N = arr.shape[0]
    obs = np.isfinite(arr[..., 0])
    count = np.zeros((N, 2), np.int32)
    for k in (0, 1):
        count[:, k] = obs[:, team_used == k].sum(1)
    p = pv[t, j]
    q = nx[t, j]
    order = np.lexsort((t, j))          # cells by column, then frame
    ts, js, ps, qs = t[order], j[order], p[order], q[order]
    brk = np.r_[True, (js[1:] != js[:-1]) | (ps[1:] != ps[:-1])]
    sidx = np.flatnonzero(brk)
    eidx = np.r_[sidx[1:], len(ts)]
    gap = (qs[sidx] - ps[sidx])
    sp_order = np.lexsort((js[sidx], ps[sidx], gap))
    keep_sorted = np.zeros(len(ts), bool)
    tm = team_used[js[sidx]]
    for s in sp_order:
        a, b = sidx[s], eidx[s]
        fr = ts[a:b]
        k = tm[s]
        ok = count[fr, k] < TARGET
        if ok.any():
            keep_sorted[a:b] = ok
            count[fr[ok], k] += 1
    keep = np.zeros(len(t), bool)
    keep[order] = keep_sorted
    return keep, count


def make_inject(cond, gid, i, stats_out):
    base_cond = "A_sim" if cond == "Acap_sim" else "A_std"

    def inject(xy, counts, block=250, rng=None):
        base = kj._orig_truncate(xy, counts, block=block, rng=rng)
        g = kj._orig_load(gid)
        team = np.asarray(g.team).astype(np.int8)
        period = np.asarray(g.period)
        S = base.shape[1]
        if cond == "Acap_sim":
            sim = kr.sim_corrupt(base, team, seed=7000 + i)
            arr, team_used, origin = sim["xy"], sim["team"], sim["origin"]
            kj.CUR["team"] = team_used
        else:
            arr, team_used = base, team
            origin = np.broadcast_to(np.arange(S, dtype=np.int32), base.shape[:2])
            kj.CUR["team"] = None
        ctx = k2.build_context(arr, team_used, period)
        t, j = ctx["t"], ctx["j"]
        q = k2.quantities(ctx, t, j)
        keep, count = apply_cap(arr, ctx, team_used)
        out = arr.copy()
        out[t[keep], j[keep]] = q["A"][keep].astype(np.float32)
        fin = np.isfinite(arr[..., 0])
        assert np.array_equal(out[fin], arr[fin]), "cap changed observed positions"
        # statistics
        play = np.isin(period, (1, 2))
        st = dict(cells=int(len(t)), kept=int(keep.sum()), dropped=int((~keep).sum()),
                  kept_share=float(keep.mean()) if len(t) else float("nan"))
        for k in (0, 1):
            n = np.isfinite(out[:, team_used == k, 0]).sum(1)[play]
            no = fin[:, team_used == k].sum(1)[play]
            st[f"team{k}"] = dict(mean=float(n.mean()), lt11=float((n < 11).mean()), eq11=float((n == 11).mean()),
                                  gt11=float((n > 11).mean()), max=int(n.max()),
                                  obs_lt11=float((no < 11).mean()), obs_mean=float(no.mean()))
        # position error of kept imputed cells vs truth of the true id (origin at last seen frame p)
        pp = ctx["pv"][t, j]
        oid = origin[pp, j]
        ok = (oid >= 0)
        y = np.full((len(t), 2), np.nan)
        y[ok] = xy[t[ok], oid[ok]]
        err = np.hypot(*(q["A"] - y).T)
        for name, sel in (("kept", keep), ("dropped", ~keep)):
            e = err[sel & np.isfinite(err)]
            st[f"err_{name}"] = dict(n=int(len(e)), median=float(np.median(e)) if len(e) else None,
                                     p90=float(np.percentile(e, 90)) if len(e) else None)
        st["origin_changes_in_span"] = float(np.mean(origin[ctx["nx"][t, j].clip(0, len(origin) - 1), j] != oid))
        np.savez_compressed(os.path.join(kj.cdir(cond), f"err_{gid}.npz"), err_kept=err[keep & np.isfinite(err)].astype(np.float32))
        if cond == "Acap_sim":
            ss = {k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in sim["stats"].items()}
            with open(os.path.join(kj.cdir(cond), f"simstats_{gid}.json"), "w") as fh:
                json.dump(ss, fh)
        with open(os.path.join(kj.cdir(cond), f"capstats_{gid}.json"), "w") as fh:
            json.dump(st, fh)
        log(f"{cond} {gid}: {st}")
        return out
    return inject


def match_stage(cond, gid):
    os.makedirs(kj.cdir(cond), exist_ok=True)
    if os.path.exists(os.path.join(kj.cdir(cond), f"capstats_{gid}.json")) and \
            os.path.exists(os.path.join(kj.cdir(cond), f"pdead_{gid}.npz")):
        log(f"{cond} {gid}: match cached, skip")
        return
    i = GIDS.index(gid)
    kj.e68.OUT = kj.cdir(cond)
    kj.dfl_lib.load_game = kj._load_game_proxy
    kj.e68.truncate_like = make_inject(cond, gid, i, None)
    try:
        kj.e68.match(gid)
    finally:
        kj.e68.truncate_like = kj._orig_truncate
        kj.dfl_lib.load_game = kj._orig_load
        kj.CUR["team"] = None
    gc.collect()


def report():
    recs = ["sf1", "mf1", "poss_pm", "rec_lt2", "rec_2to5", "rec_ge5"]
    frames = {}
    for cond, d in (("Acap_sim", OUT), ("Acap_std", OUT), ("a_sim", kj.OUT.replace("ki2c", "ki2b")),
                    ("A_sim", kj.OUT.replace("ki2c", "ki2b"))):
        rows = []
        for gid in GIDS:
            p = os.path.join(d, cond, f"judge_{gid}.json")
            if not os.path.exists(p):
                print("missing", p)
                break
            with open(p) as fh:
                rows.extend(json.load(fh)["rows"])
        else:
            df = pd.DataFrame(rows)
            cols = [c for c in df.columns if c not in ("gid", "cond", "mask")]
            frames[cond] = df.groupby("gid")[cols].mean().loc[GIDS]
    ki1 = pd.read_csv(kj.KI1_CSV)
    ki1 = ki1[(ki1["mask"] == "donor_mean") & (ki1["condition"] == "a")].set_index("gid").loc[GIDS]
    ki2 = pd.read_csv(kj.KI2_CSV)
    ki2 = ki2[ki2["method"] == "A"].set_index("gid").loc[GIDS]
    frames["a"], frames["A"] = ki1, ki2
    pd.set_option("display.width", 250)
    names = [c for c in ("a_sim", "A_sim", "Acap_sim", "a", "A", "Acap_std") if c in frames]
    tab = pd.DataFrame({c: frames[c]["sf1"] for c in names})
    print(tab.round(4).to_string())
    print("means:", tab.mean().round(4).to_dict())

    def cmp(x, y):
        if x in frames and y in frames:
            d = frames[x]["sf1"] - frames[y]["sf1"]
            print(f"{x} - {y}: mean {d.mean():+.4f}  W/L {(d > 1e-9).sum()}/{(d < -1e-9).sum()}  per match {d.round(4).tolist()}")
    cmp("Acap_sim", "a_sim"); cmp("Acap_sim", "A_sim"); cmp("A_sim", "a_sim")
    cmp("Acap_std", "A"); cmp("Acap_std", "a"); cmp("A", "a")
    for c in names:
        m = frames[c][recs].mean()
        print(f"{c:>9}: " + " ".join(f"{r}={m[r]:.4f}" for r in recs))
    for cond in CONDS:
        ks, ds, errs = 0, 0, []
        t11 = {0: [], 1: []}
        for gid in GIDS:
            p = os.path.join(OUT, cond, f"capstats_{gid}.json")
            if not os.path.exists(p):
                continue
            s = json.load(open(p))
            ks += s["kept"]; ds += s["dropped"]
            print(f"  {cond} {gid}: kept {s['kept']} dropped {s['dropped']} ({s['kept_share']:.2%}); "
                  f"team0 lt11/eq11/gt11 {s['team0']['lt11']:.3f}/{s['team0']['eq11']:.3f}/{s['team0']['gt11']:.3f} max {s['team0']['max']}; "
                  f"team1 {s['team1']['lt11']:.3f}/{s['team1']['eq11']:.3f}/{s['team1']['gt11']:.3f} max {s['team1']['max']}; "
                  f"obs<11 {s['team0']['obs_lt11']:.3f}/{s['team1']['obs_lt11']:.3f}; "
                  f"err kept med/p90 {s['err_kept']['median']:.2f}/{s['err_kept']['p90']:.2f}, "
                  f"err dropped {s['err_dropped']['median']}/{s['err_dropped']['p90']}; origin-change {s['origin_changes_in_span']:.3f}")
            z = np.load(os.path.join(OUT, cond, f"err_{gid}.npz"))
            errs.append(z["err_kept"])
        if errs:
            e = np.concatenate(errs)
            print(f"  {cond} TOTAL kept {ks} dropped {ds}; kept error median {np.median(e):.2f} p90 {np.percentile(e, 90):.2f}")


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "match":
        match_stage(sys.argv[2], sys.argv[3])
    elif c == "lomo":
        kj.lomo_stage(sys.argv[2], sys.argv[3])
    elif c == "judge":
        kj.judge_stage(sys.argv[2], sys.argv[3])
    elif c == "report":
        report()
    elif c == "all":
        for g in (GIDS if len(sys.argv) < 4 else [sys.argv[3]]):
            match_stage(sys.argv[2], g)
    else:
        raise SystemExit("unknown")
