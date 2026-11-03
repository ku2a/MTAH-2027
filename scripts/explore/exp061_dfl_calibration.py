"""exp-061 (idea XM4): legal calibration of v6's emissions against the real DFL labels.

Question: is calibration (rather than better models) what blocks short possessions? exp-058 showed the
decoder is very sensitive to the team-emission confidence. Here the emissions of v6 are calibrated per
source on DFL labels, the v6 decoder is kept unchanged, and the decoder temperature is gridded.

Sources (v6 pieces, exp057 caches):
  p_ball  raw ball emission = sig(0.5 logit(base) + 0.5 logit(mid)); fitted on play & native & team-labelled
  p_free  free emission; fitted on team-labelled frames (H or A)
  p_dead  p_dead_w8; fitted on play frames (label = provider dead)
Recombination as v6: p_team = where(vis & native, sig(logit p_ball + logit p_free - logit prior), p_free),
p_team = P(away). Donor visibility masks as exp057 (leak-aware: vis is not ANDed with native).

Folds: calibrators fitted on DFL-tune (5 matches, pooled) and applied to DFL-test (2 matches); LOMO view:
for each of the 7 matches, calibrators fitted on the other 6. Selection (decoder temperature) only on
DFL-tune; DFL-test is reported, never used to choose anything.

Calibrators: isotonic (output clipped to [1e-3, 1-1e-3]), Platt (a * logit + b), temperature (T * logit,
T fitted by log-loss). The decoder (exp053.decode_cfg -> hmm3.viterbi3, unchanged) clips emissions to
[0.02, 0.98] internally, so calibration only matters inside that range.

RV7 diagnostic: residual e = y - p_team (team-labelled frames, native-based p_team), autocorrelation via
FFT, correlation length L = first lag with ACF < 1/e (frames), implied temperature 1/L.

Stages (run in order; each one is resumable):
  calib  calibrators (cache: cal_fits.pkl), reliability.csv, calib.csv, RV7 rows in calib.csv
  grid   decodes: emission {raw, iso, platt, temp} x fold {none, tune, lomo} x temp grid x 7 matches x 4 donors
         -> temp_grid.csv (per donor rows; resumable, ~20-40 min)
  report donor means appended to temp_grid.csv, tables printed

    OMP_NUM_THREADS=2 uv run python scripts/explore/exp061_dfl_calibration.py --stage calib
    OMP_NUM_THREADS=2 uv run python scripts/explore/exp061_dfl_calibration.py --stage grid
    OMP_NUM_THREADS=2 uv run python scripts/explore/exp061_dfl_calibration.py --stage report
"""
import argparse
import os
import pickle
import resource
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "scripts", "explore"))
sys.path.insert(0, os.path.join(ROOT, "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import minimize, minimize_scalar  # noqa: E402
from sklearn.isotonic import IsotonicRegression  # noqa: E402

import dfl_lib  # noqa: E402
import exp057_dfl_judge as J  # noqa: E402
from common import pm  # noqa: E402
from exp026_v5 import barath_inputs, logit, sig  # noqa: E402
from exp053_short_spells import decode_cfg  # noqa: E402

OUT = os.path.join(ROOT, "out", "explore", "exp061")
REL_CSV = os.path.join(OUT, "reliability.csv")
CAL_CSV = os.path.join(OUT, "calib.csv")
GRID_CSV = os.path.join(OUT, "temp_grid.csv")
FITS_PKL = os.path.join(OUT, "cal_fits.pkl")
ALL = list(dfl_lib.MATCHES)
TUNE = ["J03WOH", "J03WOY", "J03WPY", "J03WQQ", "J03WR9"]
TEST = ["J03WMX", "J03WN1"]
TEMPS = (0.4, 0.6, 0.85, 1.0, 1.5)
DEFAULT_T = 0.85
CALS = ("iso", "platt", "temp")  # isopt (isotonic on recombined p_team) is handled in stage_grid
SOURCES = ("p_ball", "p_free", "p_dead", "p_team")
FIT_SOURCES = ("p_ball", "p_free", "p_dead")
N_BINS = 10
EPS = 1e-6
ACF_MAX = 1000
METRICS = ("sf1", "mf1", "acc", "ep_f1", "poss_pm", "pctD", "lag_med", "lag_gt15",
           "rec_lt2", "rec_2to5", "rec_ge5")
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


# ----------------------------------------------------------------------------- data
def load_all():
    bv, _ = barath_inputs()
    bv = np.asarray(bv, bool)
    M = {}
    for g in ALL:
        d = J.load_match(g)
        d["masks"] = J.donor_masks(d["play"], bv)
        d["p_free"] = d["p_free"].astype(np.float64)
        d["raw_ball"] = sig(0.5 * logit(d["p_base"].astype(np.float64)) + 0.5 * logit(d["p_mid"].astype(np.float64)))
        d["pdead8"] = d["pdead"]["w8"].astype(np.float64)
        d["team_lab"] = d["play"] & ((d["codes"] == pm.H) | (d["codes"] == pm.A))
        d["away"] = (d["codes"] == pm.A).astype(np.float64)
        d["dead"] = (d["codes"] == pm.D).astype(np.float64)
        M[g] = d
    return M


def emissions(d, kind, cals):
    """Ball, free and dead emissions after the calibrator `kind` (raw when kind is None)."""
    if kind is None:
        return d["raw_ball"], d["p_free"], d["pdead8"]
    return (apply(kind, cals[(kind, "p_ball")], d["raw_ball"]),
            apply(kind, cals[(kind, "p_free")], d["p_free"]),
            apply(kind, cals[(kind, "p_dead")], d["pdead8"]))


def p_team(pb, pf, d, vis):
    """v6 recombination: ball and free terms with the prior removed once; free alone where no ball."""
    comb = sig(logit(pb) + logit(pf) - logit(d["prior"]))
    return np.where(vis & d["native"], comb, pf)


def view(d, src, kind, cals):
    """(p, y) of one source over its evaluation frames, raw or calibrated."""
    pb, pf, pdd = emissions(d, kind, cals)
    if src == "p_ball":
        p, y, m = pb, d["away"], d["play"] & d["native"] & d["team_lab"]
    elif src == "p_free":
        p, y, m = pf, d["away"], d["team_lab"]
    elif src == "p_dead":
        p, y, m = pdd, d["dead"], d["play"]
    else:  # p_team, native-based (the emission the decoder sees where the ball is present)
        p, y, m = np.where(d["native"], sig(logit(pb) + logit(pf) - logit(d["prior"])), pf), d["away"], d["team_lab"]
    m = m & np.isfinite(p)
    return p[m], y[m]


def pooled(M, gids, src, kind=None, cals_of=None):
    parts = [view(M[g], src, kind, cals_of(g) if cals_of else None) for g in gids]
    return np.concatenate([p for p, _ in parts]), np.concatenate([y for _, y in parts])


# ----------------------------------------------------------------------------- calibrators
def fit(kind, p, y):
    z = logit(p)
    if kind == "iso":
        return IsotonicRegression(out_of_bounds="clip").fit(p, y)
    if kind == "temp":
        r = minimize_scalar(lambda t: clipped_ll(sig(t * z), y), bounds=(0.05, 5.0), method="bounded")
        return float(r.x)
    r = minimize(lambda ab: clipped_ll(sig(ab[0] * z + ab[1]), y), x0=[1.0, 0.0], method="Nelder-Mead")
    return np.asarray(r.x, float)


def apply(kind, cal, p):
    out = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    if kind == "iso":
        q = cal.predict(p[ok])
    elif kind == "temp":
        q = sig(cal * logit(p[ok]))
    else:
        q = sig(cal[0] * logit(p[ok]) + cal[1])
    out[ok] = q
    return np.clip(out, 1e-3, 1 - 1e-3)


def fit_set(M, gids):
    cals = {}
    for src in FIT_SOURCES:
        p, y = pooled(M, gids, src)
        for kind in CALS:
            cals[(kind, src)] = fit(kind, p, y)
    return cals


def param_str(kind, cal):
    if kind == "iso":
        return f"n_knots={len(cal.X_thresholds_)}"
    if kind == "temp":
        return f"T={cal:.3f}"
    return f"a={cal[0]:.3f},b={cal[1]:.3f}"


# ----------------------------------------------------------------------------- metrics
def clipped_ll(p, y):
    q = np.clip(p, EPS, 1 - EPS)
    return float(-np.mean(y * np.log(q) + (1 - y) * np.log(1 - q)))


def bin_stats(p, y):
    bins = np.clip((p * N_BINS).astype(int), 0, N_BINS - 1)
    n = np.bincount(bins, minlength=N_BINS).astype(float)
    sp = np.bincount(bins, weights=p, minlength=N_BINS)
    sy = np.bincount(bins, weights=y, minlength=N_BINS)
    return n, sp, sy


def ece_brier(p, y):
    n, sp, sy = bin_stats(p, y)
    ok = n > 0
    ece = float(np.sum(np.abs(sp[ok] - sy[ok])) / len(p))
    return ece, float(np.mean((p - y) ** 2))


def iso_denominator(p_raw, ref):
    """mean |logit| of the isotonic-calibrated raw source (tune fit) on the same frames."""
    q = np.clip(ref.predict(p_raw), 1e-3, 1 - 1e-3)
    return float(np.mean(np.abs(logit(q))))


def overconf(p, denom):
    """mean |logit p| of the model over mean |logit| of the isotonic-calibrated raw source (overconfidence ratio)."""
    return float(np.mean(np.abs(logit(p))) / denom)


# ----------------------------------------------------------------------------- stage calib
def acf_length(d, prior_logit):
    """RV7: correlation length of the probability residual (y - p_team) on team-labelled frames."""
    pt = np.where(d["native"], sig(logit(d["raw_ball"]) + logit(d["p_free"]) - prior_logit), d["p_free"])
    valid = d["team_lab"] & np.isfinite(pt)
    e = np.where(valid, d["away"] - pt, 0.0)
    e = np.where(valid, e - e[valid].mean(), 0.0)
    nf = 1 << int(np.ceil(np.log2(2 * len(e))))
    ac = np.fft.irfft(np.abs(np.fft.rfft(e, nf)) ** 2, nf)[:ACF_MAX + 1]
    r = ac / ac[0]
    below = np.flatnonzero(r < 1 / np.e)
    return (int(below[0]) if below.size else np.nan), r


def stage_calib(M):
    os.makedirs(OUT, exist_ok=True)
    cals_tune = fit_set(M, TUNE)
    cals_lomo = {g: fit_set(M, [h for h in ALL if h != g]) for g in ALL}
    with open(FITS_PKL, "wb") as f:
        pickle.dump(dict(tune=cals_tune, lomo=cals_lomo), f)
    log("calibrators fitted (tune and LOMO)")

    rel, cal_rows = [], []
    refs = {src: fit("iso", *pooled(M, TUNE, src)) for src in SOURCES}
    lomo_of = lambda g: cals_lomo[g]  # noqa: E731
    tune_of = lambda g: cals_tune  # noqa: E731
    for src in SOURCES:
        ref = refs[src]
        for split, gids in (("tune", TUNE), ("test", TEST)):
            p_raw, _ = pooled(M, gids, src)
            denom = iso_denominator(p_raw, ref)
            for version, kind, cof in (("raw", None, None), ("iso_tune", "iso", tune_of)):
                p, y = pooled(M, gids, src, kind, cof)
                n, sp, sy = bin_stats(p, y)
                for b in range(N_BINS):
                    if n[b]:
                        rel.append(dict(source=src, version=version, split=split, bin_lo=b / N_BINS,
                                        bin_hi=(b + 1) / N_BINS, n=int(n[b]), mean_pred=sp[b] / n[b],
                                        frac_pos=sy[b] / n[b]))
            p, y = pooled(M, gids, src)
            ece, brier = ece_brier(p, y)
            cal_rows.append(dict(source=src, method="raw", fit="-", eval=split, n=len(p), ece=ece,
                                 logloss=clipped_ll(p, y), brier=brier, overconf=overconf(p, denom), param=""))
            for kind in CALS:
                p, y = pooled(M, gids, src, kind, tune_of)
                ece, brier = ece_brier(p, y)
                cal_rows.append(dict(source=src, method=kind, fit="tune", eval=split, n=len(p), ece=ece,
                                     logloss=clipped_ll(p, y), brier=brier, overconf=overconf(p, denom),
                                     param=param_str(kind, cals_tune[(kind, src)]) if src != "p_team" else ""))
        p, y = pooled(M, ALL, src)
        denom = iso_denominator(p, ref)
        ece, brier = ece_brier(p, y)
        cal_rows.append(dict(source=src, method="raw", fit="-", eval="all7", n=len(p), ece=ece,
                             logloss=clipped_ll(p, y), brier=brier, overconf=overconf(p, denom), param=""))
        for kind in CALS:
            p, y = pooled(M, ALL, src, kind, lomo_of)
            ece, brier = ece_brier(p, y)
            cal_rows.append(dict(source=src, method=kind, fit="lomo", eval="all7", n=len(p), ece=ece,
                                 logloss=clipped_ll(p, y), brier=brier, overconf=overconf(p, denom), param=""))
        log(f"{src} done")
    pd.DataFrame(rel).to_csv(REL_CSV, index=False)

    for g in ALL:
        d = M[g]
        L, _ = acf_length(d, logit(d["prior"]))
        split = "tune" if g in TUNE else "test"
        L_s = L / J.FPS if np.isfinite(L) else np.nan
        cal_rows.append(dict(source="p_team", method="rv7_acf", fit=g, eval=split, n=int(d["team_lab"].sum()),
                             ece=np.nan, logloss=np.nan, brier=np.nan, overconf=np.nan,
                             param=f"L_frames={L},L_s={L_s:.2f},implied_T={1 / L:.4f}" if np.isfinite(L) else "L=nan"))
    pd.DataFrame(cal_rows).to_csv(CAL_CSV, index=False)
    log(f"wrote {REL_CSV}, {CAL_CSV}")


# ----------------------------------------------------------------------------- stage grid
def run_decode(d, pb, pf, pdd, temp, iso_pt=None):
    rows = []
    for name in J.DONOR_NAMES:
        vis = d["masks"][name]
        if iso_pt is None:
            pt = p_team(pb, pf, d, vis)
        else:  # calibrated recombined p_team (isotonic fitted on tune), free term where no ball
            comb = apply("iso", iso_pt, sig(logit(pb) + logit(pf) - logit(d["prior"])))
            pt = np.where(vis & d["native"], comb, pf)
        pred = decode_cfg(pt, pdd, d["prior"], d["periods"], vis, d["ball_out"], temp, 3.0, 4.0, 1.0)
        rows.append(dict(donor=name, **J.score(d, pred, vis)))
    return rows


def stage_grid(M):
    with open(FITS_PKL, "rb") as f:
        fits = pickle.load(f)
    rows = []
    done = set()
    if os.path.exists(GRID_CSV):
        old = pd.read_csv(GRID_CSV)
        rows = old.to_dict("records")
        done = set(zip(old.emission, old.scheme, old.temp.round(2), old.gid))
    # tune-fitted calibrators only (LOMO dropped to bound runtime); "isopt" = isotonic on recombined p_team
    iso_pt = fit("iso", *pooled(M, TUNE, "p_team"))
    configs = [(None, "none"), ("iso", "tune"), ("platt", "tune"), ("temp", "tune"), ("isopt", "tune")]
    for kind, scheme in configs:
        em = kind or "raw"
        for g in ALL:
            todo = [t for t in TEMPS if (em, scheme, round(t, 2), g) not in done]
            if not todo:
                continue
            d = M[g]
            if kind == "isopt":
                pb, pf, pdd = emissions(d, None, None)
                ptc = iso_pt
            else:
                cals = None if kind is None else fits["tune"]
                pb, pf, pdd = emissions(d, kind, cals)
                ptc = None
            for t in todo:
                for r in run_decode(d, pb, pf, pdd, t, ptc):
                    rows.append(dict(emission=em, scheme=scheme, temp=round(t, 2), gid=g, **r))
            pd.DataFrame(rows).to_csv(GRID_CSV, index=False)
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
            log(f"{em}/{scheme} {g} done, peak RSS {rss:.0f} MB")
    log(f"grid complete: {GRID_CSV}")


# ----------------------------------------------------------------------------- stage report
def donor_means(g):
    g = g[g.donor != "mean"]
    dm = g.groupby(["emission", "scheme", "temp", "gid"], as_index=False)[list(METRICS)].mean()
    return dm


def get(dm, em, scheme, temp, gid):
    s = dm[(dm.emission == em) & (dm.scheme == scheme) & (np.isclose(dm.temp, temp)) & (dm.gid == gid)]
    return s.iloc[0]


def scheme_of(em, fold):
    return "none" if em == "raw" else "tune"


def pick_temp(dm, em):
    """Decoder temperature with the best mean spell F1 on DFL-tune (the calibrator fold of that emission)."""
    s = dm[(dm.emission == em) & (dm.scheme == scheme_of(em, "tune")) & (dm.gid.isin(TUNE))]
    return float(s.groupby("temp").sf1.mean().idxmax())


def stage_report():
    g = pd.read_csv(GRID_CSV)
    dm = donor_means(g)
    out = pd.concat([g.assign(donor=g.get("donor", "-")), dm.assign(donor="mean")], ignore_index=True)
    out.to_csv(GRID_CSV, index=False)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    cal = pd.read_csv(CAL_CSV)
    print("\n=== calibration (ECE / logloss / Brier / overconf ratio) ===")
    show = cal[cal.method != "rv7_acf"][["source", "method", "fit", "eval", "n", "ece", "logloss", "brier",
                                         "overconf", "param"]]
    print(show.round(4).to_string(index=False))
    print("\n=== RV7 correlation length (frames at 25 fps) ===")
    print(cal[cal.method == "rv7_acf"][["fit", "eval", "param"]].to_string(index=False))

    EMS = ("raw", "iso", "platt", "temp", "isopt")
    picks = {em: pick_temp(dm, em) for em in EMS}
    print("\nselected temperature on DFL-tune (mean spellF1 over the 5 tune matches):", picks)
    for em in EMS:
        sc = scheme_of(em, "tune")
        sub = dm[(dm.emission == em) & (dm.scheme == sc)]
        tb = sub[sub.gid.isin(TUNE)].groupby("temp")[["sf1"]].mean().rename(columns={"sf1": "tune"})
        te = sub[sub.gid.isin(TEST)].groupby("temp")[["sf1"]].mean().rename(columns={"sf1": "test"})
        print(f"\n--- temperature grid, emission {em} (fold {sc}) ---")
        print(tb.join(te).round(4).to_string())

    print("\n=== DFL-test table (tune-fitted calibrators) ===")
    rows = []
    variants = [("v6 (raw)", "raw", DEFAULT_T), ("raw, tune-pick", "raw", picks["raw"])]
    for em in ("iso", "platt", "temp", "isopt"):
        variants.append((f"{em} @0.85", em, DEFAULT_T))
        variants.append((f"{em} @tune-pick", em, picks[em]))
    base = {gid: get(dm, "raw", "none", DEFAULT_T, gid) for gid in TEST}
    for label, em, temp in variants:
        sc = scheme_of(em, "tune")
        r = {gid: get(dm, em, sc, temp, gid) for gid in TEST}
        rec = dict(variant=label, temp=temp, sf1_test=np.mean([r[x]["sf1"] for x in TEST]))
        for gid in TEST:
            rec[f"d_{gid}"] = r[gid]["sf1"] - base[gid]["sf1"]
        rec.update(mf1_test=np.mean([r[x]["mf1"] for x in TEST]),
                   poss_pm=np.mean([r[x]["poss_pm"] for x in TEST]),
                   pctD=np.mean([r[x]["pctD"] for x in TEST]),
                   rec_lt2=np.mean([r[x]["rec_lt2"] for x in TEST]),
                   rec_2to5=np.mean([r[x]["rec_2to5"] for x in TEST]),
                   rec_ge5=np.mean([r[x]["rec_ge5"] for x in TEST]),
                   sf1_tune=dm[(dm.emission == em) & (dm.scheme == sc) & np.isclose(dm.temp, temp)
                               & dm.gid.isin(TUNE)].sf1.mean())
        rows.append(rec)
    print(pd.DataFrame(rows).round(4).to_string(index=False))

    judge = os.path.join(OUT.replace("exp061", "exp057"), "judge.csv")
    if os.path.exists(judge):
        j = pd.read_csv(judge)
        jv = j[(j.variant == "v6") & (j.ballout == "on") & (j["mask"] == "donor_mean")].set_index("gid").sf1
        mine = {gid: float(get(dm, "raw", "none", DEFAULT_T, gid).sf1) for gid in ALL}
        print("sanity vs exp057 judge.csv (v6 donor mean, abs diff):",
              {gid: round(abs(mine[gid] - float(jv[gid])), 6) for gid in ALL})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("calib", "grid", "report"), required=True)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if args.stage == "report":
        stage_report()
    else:
        M = load_all()
        log(f"loaded {len(M)} matches")
        if args.stage == "calib":
            stage_calib(M)
        else:
            stage_grid(M)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    log(f"stage {args.stage} done, peak RSS {rss:.0f} MB")


if __name__ == "__main__":
    main()
