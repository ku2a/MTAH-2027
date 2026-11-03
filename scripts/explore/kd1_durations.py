"""KD1 (Suite K): possession run durations, ground truth vs v6deg / v7deg decoded output.

Question: is the H/A duration distribution of the truth non-geometric (mode > 0), and does v7deg
lose mainly runs of 1-5 s or runs under 1 s? Decides whether an Erlang / gamma HSMM decoder (KD2) is
worth trying. Reuses the exp-068 judge (7 DFL matches, players degraded like BAR-ATH, 4 donor masks).

Runs are maximal constant H / A / D segments inside each play period (X breaks a run; period edges
cut runs, so the first and last run of a period are censored). Truth runs are computed once per match.

Outputs (out/explore/kd1/):
  runs.csv         one row per run: source (truth / v6deg / v7deg), gid, mask, state, start, end,
                   n_frames, dur_s, vis_share, vis_ge50, prev_kind, next_kind
                   (truth rows: vis_* averaged over the 4 masks, vis_ge50 is the fraction of masks)
  fits.csv         MLE fits per (source, group HA / D): geometric (frame counts), gamma, invgauss,
                   lognorm (seconds, floc=0). Log-likelihoods are on the frame-count pmf
                   (cell [(n-0.5)/25, (n+0.5)/25)), so AIC is comparable across families within a
                   (source, group). Pooled over matches and, for predictions, over the 4 masks.
  ratio_bins.csv   H/A run counts per 0.5 s bin: truth, mean over masks of predictions, ratio.
  fusions.csv      long-form (kind, source, mask, metric, value): fusion stats for predicted H/A
                   runs > 5 s, and short-run anatomy (kind="anatomy").

    OMP_NUM_THREADS=2 systemd-run --user --scope -q -p MemoryMax=1500M -p MemorySwapMax=0 \
        uv run python scripts/explore/kd1_durations.py
"""
import gc
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

import dfl_lib  # noqa: E402
import exp068_dfl_judge as ej  # noqa: E402
from exp026_v5 import FPS, barath_inputs  # noqa: E402
from exp057_dfl_judge import decode, donor_masks, score  # noqa: E402
from common import pm  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "out", "explore", "kd1")
SOURCES = ("v6deg", "v7deg")
STATE_NAME = {pm.H: "H", pm.A: "A", pm.D: "D"}
BIN_S = 0.5
N_BINS = 20  # 0-10 s in 0.5 s bins, then ">10 s"
SANITY_TOL = 0.002


def runs_of(codes, periods):
    """Maximal constant H/A/D runs inside each period. Returns [(start, end, state, period_index)]."""
    out = []
    for pi, (a, b) in enumerate(periods):
        seg = codes[a:b]
        if len(seg) == 0:
            continue
        change = np.flatnonzero(np.diff(seg) != 0) + 1
        starts = np.concatenate(([0], change))
        ends = np.concatenate((change, [len(seg)]))
        for s, e in zip(starts, ends):
            st = int(seg[s])
            if st in STATE_NAME:
                out.append((a + int(s), a + int(e), st, pi))
    return out


def neighbour_kinds(runs):
    """For each run, the kind of the previous and next run in the same period: edge / D / same / other."""
    res = []
    for i, (s, e, st, pi) in enumerate(runs):
        kinds = []
        for j in (i - 1, i + 1):
            if j < 0 or j >= len(runs) or runs[j][3] != pi:
                kinds.append("edge")
                continue
            ost = runs[j][2]
            if ost == pm.D:
                kinds.append("D")
            elif st == pm.D:
                kinds.append("D")
            elif ost == st:
                kinds.append("same")
            else:
                kinds.append("other")
        res.append(tuple(kinds))
    return res


def change_points(runs):
    """Start frames of H/A runs whose team differs from the previous H/A run of the same period (D skipped)."""
    cps, last, last_pi = [], None, None
    for s, _e, st, pi in runs:
        if st == pm.D:
            continue
        if last is not None and pi == last_pi and st != last:
            cps.append(s)
        last, last_pi = st, pi
    return np.array(sorted(cps), dtype=np.int64)


def run_records(source, gid, mask, runs, vis_share, vis_ge50):
    kinds = neighbour_kinds(runs)
    rows = []
    for (s, e, st, _pi), (pk, nk) in zip(runs, kinds):
        rows.append(dict(source=source, gid=gid, mask=mask, state=STATE_NAME[st],
                         group="D" if st == pm.D else "HA", start=s, end=e, n_frames=e - s,
                         dur_s=(e - s) / FPS, vis_share=vis_share(s, e), vis_ge50=vis_ge50(s, e),
                         prev_kind=pk, next_kind=nk))
    return rows


def fit_block(frames):
    """Fit geometric (frames), gamma, invgauss, lognorm (seconds). Returns one dict per family."""
    x = np.asarray(frames, float)
    t = x / FPS
    out = []
    p = 1.0 / x.mean()
    ll = float(np.sum(np.log(p) + (x - 1) * np.log1p(-p))) if p < 1 else np.nan
    out.append(dict(dist="geometric", params=f"p={p:.4f} (per frame)", k=1, loglik=ll,
                    mode_s=1 / FPS, median_fit_s=np.ceil(np.log(0.5) / np.log1p(-p)) / FPS,
                    mean_fit_s=1 / (p * FPS)))
    for name, dist in (("gamma", stats.gamma), ("invgauss", stats.invgauss), ("lognorm", stats.lognorm)):
        try:
            par = dist.fit(t, floc=0)
            cell = dist.cdf((x + 0.5) / FPS, *par) - dist.cdf((x - 0.5) / FPS, *par)
            ll = float(np.sum(np.log(np.clip(cell, 1e-300, None))))
            grid = np.linspace(0.005, 60, 12000)
            mode = float(grid[np.argmax(dist.pdf(grid, *par))])
            ptxt = ", ".join(f"{v:.4g}" for v in par)
            out.append(dict(dist=name, params=f"(shape..., loc, scale)=({ptxt})", k=2, loglik=ll, mode_s=mode,
                            median_fit_s=float(dist.median(*par)), mean_fit_s=float(dist.mean(*par))))
        except Exception as exc:  # a failed fit must not hide the others
            out.append(dict(dist=name, params=f"fit failed: {exc}", k=2, loglik=np.nan, mode_s=np.nan,
                            median_fit_s=np.nan, mean_fit_s=np.nan))
    for r in out:
        r["aic"] = 2 * r["k"] - 2 * r["loglik"]
        r["n"] = len(x)
        r["median_emp_s"] = float(np.median(t))
        r["mean_emp_s"] = float(np.mean(t))
    return out


def process(gid, bv, rows, sanity, changes_rows):
    d, z = ej.degraded_match(gid)
    masks = donor_masks(d["play"], bv)
    vis_all = {m: np.asarray(v, bool) for m, v in masks.items()}
    periods = d["periods"]

    def share(m):
        return lambda s, e: float(vis_all[m][s:e].mean())

    def vis_avg(s, e):
        return float(np.mean([vis_all[m][s:e].mean() for m in vis_all]))

    def vis_frac(s, e):
        return float(np.mean([vis_all[m][s:e].mean() >= 0.5 for m in vis_all]))

    truth_runs = runs_of(d["gt_fill"], periods)
    rows.extend(run_records("truth", gid, "truth", truth_runs, vis_avg, vis_frac))
    cps = change_points(truth_runs)

    variants = ej.variants(d, z)
    for vname in SOURCES:
        pv, pf, prior = variants[vname]
        dd = dict(d, prior=prior)
        for mname, vis in vis_all.items():
            pt = np.where(vis & d["native"], pv, pf)
            pred = decode(pt, d["pdead"]["w8"], dd, vis, d["ball_out"])
            runs = runs_of(pred, periods)
            rows.extend(run_records(vname, gid, mname, runs, share(mname),
                                    lambda s, e, m=mname: float(vis_all[m][s:e].mean() >= 0.5)))
            # fusion: predicted H/A runs > 5 s with a true change point strictly inside
            for s, e, st, _pi in runs:
                if st == pm.D or (e - s) / FPS <= 5:
                    continue
                n_in = int(np.searchsorted(cps, e, "left") - np.searchsorted(cps, s, "right"))
                changes_rows.append(dict(source=vname, gid=gid, mask=mname, n_changes=n_in))
            if vname == "v7deg":
                sc = score(d, pred, vis)
                sanity.append(dict(gid=gid, mask=mname, sf1=sc["sf1"], poss_pm=sc["poss_pm"]))
            del pred, runs
        print(f"  {gid} {vname} done", flush=True)
    del d, z, variants, truth_runs, vis_all, masks
    gc.collect()


def check_sanity(sanity, gid):
    ref = pd.read_csv(os.path.join(ROOT, "out", "explore", "exp068", "dfl_judge.csv"))
    ref = ref[(ref["gid"] == gid) & (ref["variant"] == "v7deg")].iloc[0]
    mine = pd.DataFrame([r for r in sanity if r["gid"] == gid])
    sf1, pp = mine["sf1"].mean(), mine["poss_pm"].mean()
    d_sf1, d_pp = abs(sf1 - ref["sf1"]), abs(pp - ref["poss_pm"])
    print(f"sanity {gid}: sf1 {sf1:.4f} (ref {ref['sf1']:.4f}, diff {d_sf1:.4f}); "
          f"poss_pm {pp:.4f} (ref {ref['poss_pm']:.4f}, diff {d_pp:.4f})", flush=True)
    if d_sf1 > SANITY_TOL or d_pp > SANITY_TOL:
        raise SystemExit("sanity check failed: v7deg does not reproduce exp-068 within 0.002; aborting")


def main():
    os.makedirs(OUT, exist_ok=True)
    bv = np.asarray(barath_inputs()[0], bool)
    rows, sanity, changes_rows = [], [], []
    for i, gid in enumerate(dfl_lib.MATCHES):
        process(gid, bv, rows, sanity, changes_rows)
        if i == 0:
            check_sanity(sanity, gid)  # abort before writing anything if the reproduction is off
    runs = pd.DataFrame(rows)
    runs.to_csv(os.path.join(OUT, "runs.csv"), index=False)
    for gid in dfl_lib.MATCHES[1:]:
        check_sanity(sanity, gid)
    print("sanity: all 7 matches reproduce exp-068 v7deg within tolerance", flush=True)

    # fits: per (source, group), pooled over matches (and masks for predictions)
    fit_rows = []
    for source in ("truth",) + SOURCES:
        for group in ("HA", "D"):
            sub = runs[(runs["source"] == source) & (runs["group"] == group)]
            res = fit_block(sub["n_frames"].values)
            best_aic = min(r["aic"] for r in res)
            for r in res:
                fit_rows.append(dict(source=source, group=group, **{k: r[k] for k in (
                    "dist", "n", "params", "loglik", "aic", "mode_s", "median_fit_s", "mean_fit_s",
                    "median_emp_s", "mean_emp_s")}, best=bool(r["aic"] == best_aic)))
    fits = pd.DataFrame(fit_rows)
    fits.to_csv(os.path.join(OUT, "fits.csv"), index=False)

    # ratio per 0.5 s bin, H/A runs
    ha = runs[runs["group"] == "HA"].copy()
    ha["bin"] = np.minimum((ha["dur_s"] / BIN_S).astype(int), N_BINS)
    bins = pd.DataFrame({"bin": range(N_BINS + 1)})
    bins["bin_lo_s"] = bins["bin"] * BIN_S
    bins["bin_hi_s"] = bins["bin"] * BIN_S + BIN_S
    bins.loc[N_BINS, "bin_hi_s"] = np.inf
    t_cnt = ha[ha["source"] == "truth"].groupby("bin").size().reindex(bins["bin"], fill_value=0).values
    bins["truth_n"] = t_cnt
    for src in SOURCES:
        per_mask = (ha[ha["source"] == src].groupby(["mask", "bin"]).size()
                    .unstack("bin").reindex(columns=range(N_BINS + 1), fill_value=0))
        mean_n = per_mask.mean(axis=0).values
        bins[f"{src}_n_mean"] = mean_n
        bins[f"{src}_ratio"] = mean_n / np.where(t_cnt > 0, t_cnt, np.nan)
        bins[f"{src}_ratio_min"] = (per_mask.min(axis=0).values / np.where(t_cnt > 0, t_cnt, np.nan))
        bins[f"{src}_ratio_max"] = (per_mask.max(axis=0).values / np.where(t_cnt > 0, t_cnt, np.nan))
    bins.to_csv(os.path.join(OUT, "ratio_bins.csv"), index=False)

    # fusions and anatomy (long form)
    fus = []
    ch = pd.DataFrame(changes_rows)
    for src in SOURCES:
        sub = ch[ch["source"] == src]
        per_mask = []
        for m, g in sub.groupby("mask"):
            per_mask.append(dict(mask=m, n=len(g), pct=float((g["n_changes"] >= 1).mean() * 100),
                                 mean_ch=float(g["n_changes"].mean())))
            for k, v in (("n_long_runs", len(g)), ("pct_with_change", per_mask[-1]["pct"]),
                         ("mean_changes", per_mask[-1]["mean_ch"])):
                fus.append(dict(kind="fusion", source=src, mask=m, metric=k, value=v))
        pm_df = pd.DataFrame(per_mask)
        fus.append(dict(kind="fusion", source=src, mask="mean_over_masks", metric="pct_with_change",
                        value=pm_df["pct"].mean()))
        fus.append(dict(kind="fusion", source=src, mask="mean_over_masks", metric="mean_changes",
                        value=pm_df["mean_ch"].mean()))
    edges = [("lt1", 0, 1), ("1to2", 1, 2), ("2to5", 2, 5), ("ge5", 5, np.inf)]
    for src in ("truth",) + SOURCES:
        sub = ha[ha["source"] == src]
        for m, g in sub.groupby("mask"):
            for name, lo, hi in edges:
                share = float(((g["dur_s"] >= lo) & (g["dur_s"] < hi)).mean())
                fus.append(dict(kind="anatomy", source=src, mask=m, metric=f"share_{name}", value=share))
            fus.append(dict(kind="anatomy", source=src, mask=m, metric="n_ha_runs", value=len(g)))
    fdf = pd.DataFrame(fus)
    fdf.to_csv(os.path.join(OUT, "fusions.csv"), index=False)

    # ---- compact summary ----
    pd.set_option("display.width", 200)
    print("\n== fits (AIC best marked *) ==")
    f = fits.copy()
    f["best"] = np.where(f["best"], "*", "")
    print(f[["source", "group", "dist", "n", "loglik", "aic", "best", "mode_s", "median_fit_s", "mean_fit_s",
             "median_emp_s", "mean_emp_s"]].round(3).to_string(index=False))
    print("\n== H/A runs per 0.5 s bin: truth count, pred mean over masks, ratio (min-max over masks) ==")
    show = bins.copy()
    show["bin"] = show.apply(lambda r: f"{r.bin_lo_s:.1f}-{r.bin_hi_s:.1f}" if np.isfinite(r.bin_hi_s)
                             else f">{r.bin_lo_s:.1f}", axis=1)
    for src in SOURCES:
        show[f"{src}"] = show.apply(lambda r: f"{r[f'{src}_ratio']:.2f} ({r[f'{src}_ratio_min']:.2f}-"
                                    f"{r[f'{src}_ratio_max']:.2f}) n={r[f'{src}_n_mean']:.0f}", axis=1)
    print(show[["bin", "truth_n", *SOURCES]].to_string(index=False))
    for src in SOURCES:
        lo = bins[bins["bin_lo_s"] < 1]
        mid = bins[(bins["bin_lo_s"] >= 1) & (bins["bin_lo_s"] < 5)]
        hi = bins[bins["bin_lo_s"] >= 5]
        for name, sel in (("<1 s", lo), ("1-5 s", mid), (">=5 s", hi)):
            deficit = sel["truth_n"].sum() - sel[f"{src}_n_mean"].sum()
            print(f"{src} missing H/A runs {name}: {deficit:.0f} of {sel['truth_n'].sum()} "
                  f"({deficit / max(sel['truth_n'].sum(), 1):+.1%})")
    print("\n== fusions (predicted H/A runs > 5 s) ==")
    print(fdf[(fdf["kind"] == "fusion") & (fdf["mask"] == "mean_over_masks")].round(3).to_string(index=False))
    print("\n== short-run anatomy (share of H/A runs; predictions mean over masks) ==")
    an = fdf[fdf["kind"] == "anatomy"].pivot_table(index=["source", "metric"], columns="mask", values="value")
    an["mean"] = an.mean(axis=1)
    print(an[["mean"]].round(3).to_string())
    print("\nruns.csv rows:", len(runs), "| outputs in", OUT)


if __name__ == "__main__":
    main()
