"""exp-019: ball-free live/dead model trained on Metrica (3 external matches with event labels),
evaluated leave-one-game-out there, then transferred to our match (D-T5 moved forward: the public
window has only 4 stoppages, too few to choose a D model).

Steps
  1. features (deadlib) for Metrica games 1-3 and for our match (cached in out/explore/metrica/)
  2. LOGO GBM on Metrica -> frame AUC vs the v2 speed rule (3 s centred mean speed)
  3. alive/dead decoding (hmm3, D chain) on Metrica: decoder parameters chosen by LOGO episode F1
     on Metrica only; spellF1 proxy with the event-derived possession and an oracle team
  4. model trained on all 3 games -> P(dead) on our match: read-only public-window AUC, full-match
     D share and stoppages / min (no GT)
    uv run python scripts/explore/exp019_metrica_dead.py
"""
import itertools
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

import common  # noqa: E402,F401  (chdir to out/explore, pm on the path)
from common import LO, HI, HALVES, OUT, gt_codes, pm, atd  # noqa: E402
from deadlib import dead_features, base_signals  # noqa: E402
from hmm3 import dead_only, episode_scores, D  # noqa: E402
from metrica_lib import load_game, possession_codes, PITCH  # noqa: E402

T0 = time.time()
FD = os.path.join(OUT, "metrica")
os.makedirs(FD, exist_ok=True)
STEP = 5


def tick(m):
    print(f"[{time.time() - T0:6.1f}s] {m}", flush=True)


def feats(name, fn):
    path = os.path.join(FD, f"feat_{name}.npz")
    if not os.path.exists(path):
        df = fn()
        np.savez_compressed(path, X=df.values.astype(np.float32), cols=np.array(df.columns, dtype=str))
    z = np.load(path)
    return pd.DataFrame(z["X"], columns=z["cols"])


games = {gid: load_game(gid) for gid in (1, 2, 3)}
F = {gid: feats(f"game{gid}", lambda g=g: dead_features(g.xy, g.team, PITCH)) for gid, g in games.items()}
tick("metrica features")
cols = list(F[1].columns)


def speed_score(sig):  # v2 rule as a score: minus the 3 s centred mean of the mean player speed
    return -sig["sp_mean"].rolling(75, center=True, min_periods=1).mean().values


# ------------------------------------------------------------------ 2. LOGO frame AUC
P = {}
print("\n=== LOGO frame AUC (dead vs alive, play frames) ===")
for gid, g in games.items():
    play = g.period > 0
    trn = [k for k in games if k != gid]
    Xtr = np.concatenate([F[k].values[(games[k].period > 0)][::STEP] for k in trn])
    ytr = np.concatenate([games[k].dead[games[k].period > 0][::STEP] for k in trn])
    clf = HistGradientBoostingClassifier(max_iter=300, random_state=0).fit(Xtr, ytr)
    p = np.full(len(play), np.nan, np.float32)
    p[play] = clf.predict_proba(F[gid].values[play])[:, 1]
    P[gid] = p
    sig = base_signals(g.xy, g.team, PITCH)
    print(f"  game {gid}: GBM AUC {roc_auc_score(g.dead[play], p[play]):.3f}   speed rule AUC "
          f"{roc_auc_score(g.dead[play], speed_score(sig)[play]):.3f}   frame acc@0.5 {np.mean((p[play] > 0.5) == g.dead[play]):.3f}")
prior_d = float(np.mean(np.concatenate([g.dead[g.period > 0] for g in games.values()])))
print(f"  Metrica dead share (prior) {prior_d:.3f}")

# ------------------------------------------------------------------ 3. decoding on Metrica


def evaluate(gid, dead):
    g = games[gid]
    play = g.period > 0
    es = episode_scores(g.dead, dead, play)
    gt = possession_codes(g)
    team = pd.Series(np.where(gt < 2, gt, np.nan)).ffill().bfill().values.astype(np.int8)
    team[gt == 3] = 3
    pred = np.where(dead & play, D, team).astype(np.int8)
    es["spell"] = pm.evaluate(gt, pred)["spell_f1_mean"]
    es["frameF1"] = 2 * np.sum(dead & g.dead & play) / (np.sum(dead & play) + np.sum(g.dead & play))
    return es


def segs(g):
    return [(int(np.flatnonzero(g.period == k)[0]), int(np.flatnonzero(g.period == k)[-1]) + 1) for k in (1, 2)]


def decode_game(gid, p, **kw):
    g = games[gid]
    out = np.zeros(len(g.period), bool)
    for a, b in segs(g):
        out[a:b] = dead_only(p[a:b], prior_d, **kw)
    return out


print("\n=== references on Metrica (oracle team; spellF1 proxy from the events) ===")
for gid, g in games.items():
    sig = base_signals(g.xy, g.team, PITCH)
    slow = sig["sp_mean"].rolling(75, center=True, min_periods=1).mean().values < 1.0
    r0 = evaluate(gid, np.zeros(len(g.period), bool))
    r1 = evaluate(gid, g.dead.copy())
    r2 = evaluate(gid, slow)
    print(f"  game {gid}: spellF1 no D {r0['spell']:.3f} | GT D {r1['spell']:.3f} | speed rule {r2['spell']:.3f} "
          f"(ep P/R {r2['prec']:.2f}/{r2['rec']:.2f}, frame F1 {r2['frameF1']:.2f})")

grid = dict(temp_d=[0.3, 0.6, 1.0], min_dead_s=[2.0, 4.0], stops_per_min=[0.6, 1.0, 1.5],
            mean_dead_s=[15.0], bias=[-0.5, 0.0, 0.5])
rows = []
for vals in itertools.product(*grid.values()):
    kw = dict(zip(grid, vals))
    res = [evaluate(gid, decode_game(gid, P[gid], **kw)) for gid in games]
    rows.append({**kw, **{k: np.mean([r[k] for r in res]) for k in res[0]},
                 "spell_min": min(r["spell"] for r in res)})
df = pd.DataFrame(rows).sort_values("f1", ascending=False)
with pd.option_context("display.width", 200):
    print("\n=== decoder grid on Metrica (mean over the 3 LOGO games), top 12 by episode F1 ===")
    print(df.head(12).round(3).to_string(index=False))
    print("\ntop 5 by spellF1 proxy:")
    print(df.sort_values("spell", ascending=False).head(5).round(3).to_string(index=False))
best = df.iloc[0]
BEST = {k: float(best[k]) for k in grid}
print("chosen on Metrica (episode F1):", BEST)
df.to_csv(os.path.join(FD, "exp019_grid.csv"), index=False)

# ------------------------------------------------------------------ 4. transfer to our match
tr = atd.load()
xy_m = tr.metros(tr.xy)
Fo = feats("barath", lambda: dead_features(xy_m, tr.equipo.astype(np.int8), atd.CAMPO))
tick("our features")
Xall = np.concatenate([F[k].values[games[k].period > 0][::STEP] for k in games])
yall = np.concatenate([games[k].dead[games[k].period > 0][::STEP] for k in games])
clf = HistGradientBoostingClassifier(max_iter=300, random_state=0).fit(Xall, yall)
p_our = clf.predict_proba(Fo[cols].values)[:, 1].astype(np.float32)
np.save(os.path.join(FD, "p_dead_metrica.npy"), p_our)
gt = gt_codes()
w = np.zeros(len(gt), bool)
w[LO:HI] = True
sig_o = base_signals(xy_m, tr.equipo.astype(np.int8), atd.CAMPO)
spd_prov = pd.Series(np.nanmean(tr.velocidad, 1)).rolling(75, center=True, min_periods=1).mean().values
print(f"\nour match, read-only public window: AUC P(dead) Metrica model {roc_auc_score(gt[w] == 2, p_our[w]):.3f} | "
      f"speed rule (SG speed) {roc_auc_score(gt[w] == 2, speed_score(sig_o)[w]):.3f} | "
      f"speed rule (provider speed, v2) {roc_auc_score(gt[w] == 2, -spd_prov[w]):.3f}")
graded = np.zeros(len(gt), bool)
for a, b in HALVES:
    graded[a:b] = True
print(f"mean P(dead) graded frames {p_our[graded].mean():.3f}; Metrica prior {prior_d:.3f}")
for kw in (BEST,):
    dm = np.zeros(len(gt), bool)
    for a, b in HALVES:
        dm[a:b] = dead_only(p_our[a:b], prior_d, **kw)
    ep = episode_scores(dm, dm, graded)["n_pred"]
    mins = graded.sum() / 25 / 60
    print(f"  decoded with {kw}: D share {dm[graded].mean():.3f}, stoppages/min {ep / mins:.2f}")
tick("done")
