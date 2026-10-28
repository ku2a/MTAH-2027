"""Aggregate check: are broadcast stretches without homography (replays, close-ups) dead ball?

Maps the broadcast homography `valid` flag onto the tactical timeline with the exp-034 offsets
and compares it with the D predicted by submission v4. Prints aggregate stats only.
"""
import json
import numpy as np
import pandas as pd

ROOT = "."  # run from the repo root
HALVES = [(11185, 90652), (110808, 190198)]
FPS = 25

off = json.load(open(f"{ROOT}/out/explore/exp034/offsets.json"))
hb = pd.read_csv(f"{ROOT}/data/broadcast/broadcast/BAR-ATH_broadcast_homography.csv", usecols=["frame", "valid"])
bvalid = np.zeros(int(hb.frame.max()) + 1, bool)
bvalid[hb.frame.values] = hb.valid.values.astype(bool)

sub = pd.read_csv(f"{ROOT}/out/submission/submission_v4.csv")
n = int(sub.frame.max()) + 1
lab = np.full(n, "?", object)
lab[sub.frame.values] = sub.label.values

t = np.arange(n)
b = np.full(n, -1)
graded = np.zeros(n, bool)
for (lo, hi), o in zip(HALVES, [off["offset_1h"], off["offset_2h"]]):
    b[lo:hi] = t[lo:hi] - o
    graded[lo:hi] = True
mapped = graded & (b >= 0) & (b < len(bvalid)) & np.isin(lab, ["H", "A", "D"])
inv = np.zeros(n, bool)
inv[mapped] = ~bvalid[b[mapped]]
isD = lab == "D"

print(f"graded frames mapped to broadcast: {mapped.sum()} / {graded.sum()}")
print(f"broadcast without homography: {inv[mapped].mean():.1%}")
print(f"P(v4=D | bc invalid) = {isD[inv].mean():.1%}   P(v4=D | bc valid) = {isD[mapped & ~inv].mean():.1%}")
print(f"P(bc invalid | v4=D) = {inv[mapped & isD].mean():.1%}   P(bc invalid | v4 live) = {inv[mapped & ~isD].mean():.1%}")


def runs(mask):
    d = np.diff(np.r_[0, mask.astype(int), 0])
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


inv_runs = [(s, e) for s, e in runs(inv) if e - s >= 2 * FPS]
d_runs = [(s, e) for s, e in runs(isD & mapped) if e - s >= 2 * FPS]
fracD = np.array([isD[s:e].mean() for s, e in inv_runs])
print(f"\ninvalid stretches >= 2 s: {len(inv_runs)}, median length {np.median([e - s for s, e in inv_runs]) / FPS:.1f} s")
print(f"  share of stretch inside v4 D: median {np.median(fracD):.0%}; stretches >= 80% D: {(fracD >= .8).mean():.0%}; <= 20% D: {(fracD <= .2).mean():.0%}")
cov = np.array([inv[s:e].any() for s, e in d_runs])
print(f"v4 D episodes >= 2 s: {len(d_runs)}; with some replay/close-up inside: {cov.mean():.0%}")

# Edge timing: for invalid stretches mostly inside D, end of stretch vs end of the containing D episode
d_end = np.array([e for s, e in d_runs])
d_start = np.array([s for s, e in d_runs])
lag_end, lag_start = [], []
for (s, e), f in zip(inv_runs, fracD):
    if f < .8:
        continue
    k = np.searchsorted(d_start, s, side="right") - 1
    if k >= 0 and d_start[k] <= s < d_end[k]:
        lag_end.append((d_end[k] - e) / FPS)
        lag_start.append((s - d_start[k]) / FPS)
lag_end, lag_start = np.array(lag_end), np.array(lag_start)
print(f"\nfor {len(lag_end)} stretches inside a D episode:")
print(f"  stretch start - D start (s): p25/50/75 = {np.percentile(lag_start, [25, 50, 75]).round(1)}")
print(f"  D end - stretch end (s):     p25/50/75 = {np.percentile(lag_end, [25, 50, 75]).round(1)}")

# BR9: last return to live inside each D episode vs the end of that episode (restart per v4)
last = []
for s, e in d_runs:
    r = [(rs, re_) for rs, re_ in inv_runs if s <= rs < e]
    if r:
        last.append((e - min(r[-1][1], e)) / FPS)
last = np.array(last)
print(f"\nD episodes with a replay/close-up: {len(last)}; restart - last return to live (s): p10/25/50/75/90 = {np.percentile(last, [10, 25, 50, 75, 90]).round(1)}")
print(f"  share returning to live <= 3 s before restart: {(last <= 3).mean():.0%}; <= 6 s: {(last <= 6).mean():.0%}")
