"""Domain shift of the ball-free live/dead features: DFL (7 matches) vs Metrica (3) vs BAR-ATH.

Measures, with the same deadlib functions the v6 submission uses:
  1. Per-frame base signals (deadlib.base_signals) on: each DFL match (full players), DFL truncated
     like BAR-ATH (deadlib.truncate_like with the BAR-ATH visible-player counts), Metrica (3 games,
     play frames) and BAR-ATH (scored halves, v6 pipeline: mask_no_velocity + dedupe, metres).
     Table: median [p10, p90] per signal and dataset, split alive/dead (DFL: status, Metrica: dead);
     BAR-ATH has no labels, so it is split by the v6 prediction D vs not D.
  2. Univariate AUC (dead vs alive) of each base signal on DFL and Metrica.
  3. Transfer check: deadlib.metrica_dead_model (trained on Metrica with the BAR-ATH counts, v6
     windows) -> P(dead) on each DFL match (full and truncated): AUC and dead share at 0.5 vs actual.
  4. Inverse check: leave-one-DFL-match-out AUC (same model class, trained on 6 DFL matches) and a
     DFL-trained (all 7) model tested on Metrica, to compare with Metrica -> DFL.

Frames are subsampled every STEP=5 for the model parts. BAR-ATH is printed only as aggregates.

    uv run python scripts/explore/dfl_domain_shift.py
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

import featlib  # noqa: E402  (chdir to out/explore, sys.path for src/)
from common import HALVES, atd, ROOT  # noqa: E402
import dfl_lib  # noqa: E402
from deadlib import (base_signals, dead_features, dedupe, mask_no_velocity,  # noqa: E402
                     metrica_dead_model, truncate_like)
from metrica_lib import load_game as load_metrica, PITCH  # noqa: E402

T0 = time.time()
STEP = 5
V6_WIN = (1, 2, 4, 8)  # exp-055 / v6
OUT_DIR = os.path.join(ROOT, "out", "explore", "dfl_eda")
os.makedirs(OUT_DIR, exist_ok=True)


def tick(msg):
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


# ------------------------------------------------------------------ 1. BAR-ATH (aggregates only)
tr = atd.load()
team_b = tr.equipo.astype(np.int8)
xy_b = dedupe(mask_no_velocity(tr.metros(tr.xy), tr.velocidad), team_b)
play_b = featlib.play_mask(tr.n_frames)
counts_b = np.isfinite(xy_b[..., 0]).sum(1)[play_b]  # visible players per frame (v6 truncation source)
N_B = tr.n_frames
hm = np.zeros(N_B, bool)
for a, b in HALVES:
    hm[a:b] = True
sub = pd.read_csv(os.path.join(ROOT, "out", "submission", "submission_v6.csv"))
lab_b = sub.set_index("frame")["label"].reindex(range(N_B)).values
base_b = base_signals(xy_b, team_b, atd.CAMPO)
SIGS = list(base_b.columns)
bar = base_b[hm].reset_index(drop=True)
bar["class"] = np.where(lab_b[hm] == "D", "D", "nonD")
bar["ds"] = "BAR"
tick(f"BAR-ATH base signals: {int(hm.sum())} scored frames, v6 D share {np.mean(lab_b[hm] == 'D'):.3f}")
del tr, xy_b, base_b

# ------------------------------------------------------------------ 2. Metrica (clean) + features
rows_m, feat_m = [], {}
for gid in (1, 2, 3):
    g = load_metrica(gid)
    play = g.period > 0
    b = base_signals(g.xy, g.team, PITCH)[play].reset_index(drop=True)
    b["class"] = np.where(g.dead[play], "dead", "alive")
    b["ds"] = "METRICA"
    b["match"] = f"M{gid}"
    rows_m.append(b)
    X = dead_features(g.xy, g.team, PITCH, windows_s=V6_WIN).values[play][::STEP].astype(np.float32)
    feat_m[gid] = (X, g.dead[play][::STEP])
    tick(f"Metrica {gid}: {int(play.sum())} play frames")
    del g
MET = pd.concat(rows_m, ignore_index=True)

# ------------------------------------------------------------------ 3. DFL (full + truncated)
rows_d, feat_d = [], {}
for mid in dfl_lib.MATCHES:
    g = dfl_lib.load_game(mid)
    keep = g.status >= 0
    pitch = g.info["pitch"]
    b_full = base_signals(g.xy, g.team, pitch)[keep].reset_index(drop=True)
    xy_t = truncate_like(g.xy, counts_b)
    b_trunc = base_signals(xy_t, g.team, pitch)[keep].reset_index(drop=True)
    for b, name in ((b_full, "DFL_full"), (b_trunc, "DFL_trunc")):
        b["class"] = np.where(g.status[keep] == 0, "dead", "alive")
        b["ds"] = name
        b["match"] = mid
        rows_d.append(b)
    Xf = dead_features(g.xy, g.team, pitch, windows_s=V6_WIN).values
    Xt = dead_features(xy_t, g.team, pitch, windows_s=V6_WIN).values
    st = g.status
    idx = np.flatnonzero(st >= 0)[::STEP]
    feat_d[mid] = dict(full=(Xf[idx].astype(np.float32), (st[idx] == 0).astype(int)),
                       trunc=(Xt[idx].astype(np.float32), (st[idx] == 0).astype(int)))
    tick(f"DFL {mid}: pitch {pitch}, {int(keep.sum())} labelled frames, dead share {np.mean(st[keep] == 0):.3f}, "
         f"truncated counts mean {np.mean(counts_b):.1f} BAR-ATH")
    del g, xy_t, Xf, Xt
DFL = pd.concat(rows_d, ignore_index=True)

ALL = pd.concat([bar, MET, DFL], ignore_index=True)
ALL.to_pickle(os.path.join(OUT_DIR, "base_signals_all.pkl"))


def q(s, p):
    return float(np.nanpercentile(s, p))


def cell(s):
    s = s.dropna()
    if len(s) == 0:
        return "nan"
    return f"{np.median(s):.3f} [{q(s, 10):.3f},{q(s, 90):.3f}]"


# ------------------------------------------------------------------ table 1: medians split by class
groups = [
    ("BAR_all", ALL[ALL.ds == "BAR"]),
    ("BAR_D", ALL[(ALL.ds == "BAR") & (ALL["class"] == "D")]),
    ("BAR_nonD", ALL[(ALL.ds == "BAR") & (ALL["class"] == "nonD")]),
    ("DFLf_alive", ALL[(ALL.ds == "DFL_full") & (ALL["class"] == "alive")]),
    ("DFLf_dead", ALL[(ALL.ds == "DFL_full") & (ALL["class"] == "dead")]),
    ("DFLt_alive", ALL[(ALL.ds == "DFL_trunc") & (ALL["class"] == "alive")]),
    ("DFLt_dead", ALL[(ALL.ds == "DFL_trunc") & (ALL["class"] == "dead")]),
    ("MET_alive", ALL[(ALL.ds == "METRICA") & (ALL["class"] == "alive")]),
    ("MET_dead", ALL[(ALL.ds == "METRICA") & (ALL["class"] == "dead")]),
]
print("\n=== 1. median [p10,p90] per signal and group (BAR scored halves; DFL 7 matches pooled) ===")
tab1 = pd.DataFrame({name: {s: cell(df[s]) for s in SIGS} for name, df in groups})
with pd.option_context("display.width", 400, "display.max_columns", 20):
    print(tab1.to_string())

# ------------------------------------------------------------------ table 2: shift and contrast
print("\n=== 2. domain shift vs BAR-ATH and dead-vs-alive contrast (units of spread) ===")
print("  gap_X = (median_X - median_BAR_all) / (p90-p10 of BAR_all); dead_X = (median_dead - median_alive)"
      " / (p90-p10 of alive), BAR: D vs nonD")
rows = []
bar_all = ALL[ALL.ds == "BAR"]
for s in SIGS:
    bar_med = np.median(bar_all[s].dropna())
    spread_b = q(bar_all[s].dropna(), 90) - q(bar_all[s].dropna(), 10)
    r = {"signal": s}
    for name, ds in (("DFLf", "DFL_full"), ("DFLt", "DFL_trunc"), ("MET", "METRICA")):
        d = ALL[ALL.ds == ds]
        r[f"gap_{name}"] = (np.median(d[s].dropna()) - bar_med) / spread_b
        al = d[d["class"] == "alive"][s].dropna()
        de = d[d["class"] == "dead"][s].dropna()
        r[f"dead_{name}"] = (np.median(de) - np.median(al)) / (q(al, 90) - q(al, 10))
    bd = bar[bar["class"] == "D"][s].dropna()
    bn = bar[bar["class"] == "nonD"][s].dropna()
    r["dead_BAR"] = (np.median(bd) - np.median(bn)) / (q(bn, 90) - q(bn, 10))
    rows.append(r)
T2 = pd.DataFrame(rows).set_index("signal")
T2["flag"] = np.where(T2["gap_DFLt"].abs() > T2["gap_MET"].abs() + 0.1, "DFL farther from BAR than Metrica", "")
with pd.option_context("display.width", 250, "display.max_columns", 20):
    print(T2.round(2).to_string())
T2.to_csv(os.path.join(OUT_DIR, "shift_table.csv"))
print("  gap_MET ~ 0 and gap_DFL large = DFL differs from BAR and Metrica does not")

# per-match DFL spread of medians (between-match noise floor)
print("\n=== 2b. DFL per-match median range (min-max over 7 matches), full and truncated ===")
pm_rows = {}
for ds in ("DFL_full", "DFL_trunc"):
    d = ALL[ALL.ds == ds]
    pm_rows[ds] = {s: f"{d.groupby('match')[s].median().min():.3f}-{d.groupby('match')[s].median().max():.3f}"
                   for s in SIGS}
with pd.option_context("display.width", 250):
    print(pd.DataFrame(pm_rows).to_string())

# ------------------------------------------------------------------ 4. univariate AUC
print("\n=== 3. univariate AUC dead vs alive (raw; 0.5 = no signal) ===")
rows = []
for s in SIGS:
    r = {"signal": s}
    for name, ds in (("DFL_full", "DFL_full"), ("DFL_trunc", "DFL_trunc"), ("METRICA", "METRICA")):
        d = ALL[(ALL.ds == ds)][[s, "class"]].dropna()
        r[name] = roc_auc_score((d["class"] == "dead").astype(int), d[s])
    rows.append(r)
T3 = pd.DataFrame(rows).set_index("signal")
T3["diff_DFLt_MET"] = T3["DFL_trunc"] - T3["METRICA"]
with pd.option_context("display.width", 200):
    print(T3.round(3).to_string())
print("  AUC of the non-truncated DFL frames is the reference for what is visible in DFL itself")

# ------------------------------------------------------------------ 5. transfer Metrica -> DFL
print("\n=== 4. transfer: Metrica-trained dead model (deadlib.metrica_dead_model, BAR-ATH counts, v6 windows) ===")
clf_m = metrica_dead_model(counts_b, windows_s=V6_WIN)
tick("Metrica model fitted")
print(f"{'match':>8} {'variant':>6} {'AUC':>7} {'share_true':>11} {'share_pred@0.5':>15}")
pool = {"full": ([], []), "trunc": ([], [])}
for mid, dd in feat_d.items():
    for v in ("full", "trunc"):
        X, y = dd[v]
        p = clf_m.predict_proba(X)[:, 1]
        pool[v][0].append(y)
        pool[v][1].append(p)
        print(f"{mid:>8} {v:>6} {roc_auc_score(y, p):7.3f} {y.mean():11.3f} {np.mean(p > 0.5):15.3f}")
for v in ("full", "trunc"):
    y = np.concatenate(pool[v][0])
    p = np.concatenate(pool[v][1])
    print(f"{'pooled':>8} {v:>6} {roc_auc_score(y, p):7.3f} {y.mean():11.3f} {np.mean(p > 0.5):15.3f}")
for gid, (X, y) in feat_m.items():
    p = clf_m.predict_proba(X)[:, 1]
    print(f"  (in-domain check) Metrica {gid} AUC of the model (trained on it too) {roc_auc_score(y, p):.3f}")
del clf_m

# ------------------------------------------------------------------ 6. inverse checks
print("\n=== 5. inverse: DFL-trained GBM, leave-one-DFL-match-out (same learner, step 5) ===")
print(f"{'held_out':>8} {'AUC_full':>9} {'AUC_trunc':>10}")
lomo = {"full": [], "trunc": []}
for mid in dfl_lib.MATCHES:
    others = [m for m in dfl_lib.MATCHES if m != mid]
    res = {}
    for v in ("full", "trunc"):
        X = np.concatenate([feat_d[m][v][0] for m in others])
        y = np.concatenate([feat_d[m][v][1] for m in others])
        clf = HistGradientBoostingClassifier(max_iter=300, random_state=0).fit(X, y)
        res[v] = roc_auc_score(feat_d[mid][v][1], clf.predict_proba(feat_d[mid][v][0])[:, 1])
        lomo[v].append(res[v])
        del clf
    print(f"{mid:>8} {res['full']:9.3f} {res['trunc']:10.3f}")
print(f"{'mean':>8} {np.mean(lomo['full']):9.3f} {np.mean(lomo['trunc']):10.3f}")

print("\n--- DFL (all 7, full+truncated) -> Metrica games, same learner ---")
X = np.concatenate([feat_d[m][v][0] for m in dfl_lib.MATCHES for v in ("full", "trunc")])
y = np.concatenate([feat_d[m][v][1] for m in dfl_lib.MATCHES for v in ("full", "trunc")])
clf_d = HistGradientBoostingClassifier(max_iter=300, random_state=0).fit(X, y)
del X, y
for gid, (Xm, ym) in feat_m.items():
    p = clf_d.predict_proba(Xm)[:, 1]
    print(f"  Metrica {gid}: AUC {roc_auc_score(ym, p):.3f}  share_true {ym.mean():.3f}  share_pred@0.5 {np.mean(p > 0.5):.3f}")
print("  compare with the Metrica -> DFL pooled AUC in section 4 (same feature set)")

print(f"\nBAR-ATH v6 D share in scored halves: {np.mean(lab_b[hm] == 'D'):.3f}  |  "
      f"DFL dead share pooled: {np.mean(ALL[ALL.ds == 'DFL_full']['class'] == 'dead'):.3f}  |  "
      f"Metrica dead share: {np.mean(MET['class'] == 'dead'):.3f}")
tick("done")
