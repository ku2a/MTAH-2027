"""exp-021b: re-choose the D decoder parameters on Metrica for the clean+trunc model (LOGO, tested
on the camera-truncated copy, which looks like our tracker), by the spellF1 proxy (oracle team).
    uv run python scripts/explore/exp021b_metrica_grid.py
"""
import itertools
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402

import common  # noqa: E402,F401
from common import OUT, pm  # noqa: E402
from hmm3 import dead_only, episode_scores, D  # noqa: E402
from metrica_lib import load_game, possession_codes  # noqa: E402

FD = os.path.join(OUT, "metrica")
games = {g: load_game(g) for g in (1, 2, 3)}
Fc = {g: np.load(os.path.join(FD, f"feat_game{g}.npz"))["X"] for g in games}
Ft = {g: np.load(os.path.join(FD, f"feat_game{g}_trunc.npz"))["X"] for g in games}
PRIOR_D = 0.352
P = {}
for gid, g in games.items():
    trn = [k for k in games if k != gid]
    X = np.concatenate([S[k][games[k].period > 0][::5] for k in trn for S in (Fc, Ft)])
    y = np.concatenate([games[k].dead[games[k].period > 0][::5] for k in trn for S in (Fc, Ft)])
    clf = HistGradientBoostingClassifier(max_iter=300, random_state=0).fit(X, y)
    p = np.full(len(g.period), np.nan, np.float32)
    pl = g.period > 0
    p[pl] = clf.predict_proba(Ft[gid][pl])[:, 1]
    P[gid] = p


def segs(g):
    return [(int(np.flatnonzero(g.period == k)[0]), int(np.flatnonzero(g.period == k)[-1]) + 1) for k in (1, 2)]


def evaluate(gid, dead):
    g = games[gid]
    pl = g.period > 0
    es = episode_scores(g.dead, dead, pl)
    gt = possession_codes(g)
    team = pd.Series(np.where(gt < 2, gt, np.nan)).ffill().bfill().values.astype(np.int8)
    team[gt == 3] = 3
    es["spell"] = pm.evaluate(gt, np.where(dead & pl, D, team).astype(np.int8))["spell_f1_mean"]
    return es


grid = dict(temp_d=[0.15, 0.3, 0.6, 1.0], min_dead_s=[2.0, 4.0, 6.0], stops_per_min=[1.0],
            mean_dead_s=[10.0, 15.0, 25.0], bias=[-1.0, -0.5, 0.0, 0.5])
rows = []
for vals in itertools.product(*grid.values()):
    kw = dict(zip(grid, vals))
    res = []
    for gid, g in games.items():
        dm = np.zeros(len(g.period), bool)
        for a, b in segs(g):
            dm[a:b] = dead_only(P[gid][a:b], PRIOR_D, **kw)
        res.append(evaluate(gid, dm))
    rows.append({**kw, **{k: np.mean([r[k] for r in res]) for k in res[0]}, "spell_min": min(r["spell"] for r in res)})
df = pd.DataFrame(rows).sort_values("spell", ascending=False)
with pd.option_context("display.width", 200):
    print("top 10 by spellF1 proxy (mean of 3 LOGO games, truncated test features):")
    print(df.head(10).round(3).to_string(index=False))
    print("\nprevious choice (exp-020b):")
    print(df[(df.temp_d == 0.3) & (df.min_dead_s == 4.0) & (df.mean_dead_s == 15.0) & (df.bias == -0.5)].round(3).to_string(index=False))
    print("\nspread of the proxy across the whole grid: min %.3f median %.3f max %.3f" % (df.spell.min(), df.spell.median(), df.spell.max()))
df.to_csv(os.path.join(FD, "exp021b_grid.csv"), index=False)
