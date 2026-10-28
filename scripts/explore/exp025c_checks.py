"""exp-025 (D-T9), step 3 checks: (a) how reliable the no-GT references are on Metrica (team of the first
stable control / first touch after a logged restart vs the event team); (b) restart model vs timing
offset around the decoded end; (c) the 136717 case (team counts in the boxes around the decoded end);
(d) where the restart model and v3 disagree, who matches the references. Run after exp025_restart_rules.py
and exp025b_restart_model.py:
    uv run python scripts/explore/exp025c_checks.py
"""
print("== (a) Metrica: reliability of the references")
import numpy as np
import pandas as pd
from metrica_lib import load_game
from restartlib import metrica_restarts
FPS = 25
tot = []
for gid in (1, 2, 3):
    g = load_game(gid)
    d = np.hypot(*(g.xy - g.ball[:, None]).transpose(2, 0, 1))
    d = np.where(np.isfinite(d), d, np.inf)
    near = np.argmin(d, 1); dmin = d[np.arange(len(d)), near]
    close = np.where(dmin < 1.5, g.team[near], -1)
    s = pd.Series(close); run = s.groupby(s.ne(s.shift()).cumsum()).cumcount().values + 1
    stab = np.where((close >= 0) & (run >= 12), close, -1)
    vis = np.isfinite(g.ball[:, 0])
    for f, t, p in metrica_restarts(g):
        w = np.where((stab[f:f + 250] >= 0) & vis[f:f + 250])[0]
        ft = np.where((dmin[f:f+250] < 2) & vis[f:f+250])[0]
        tot.append((t, stab[f + w[0]] if len(w) else -1, g.team[near[f + ft[0]]] if len(ft) else -1))
a = np.array(tot)
for j, nm in ((1, "first stable control"), (2, "first touch")):
    m = a[:, j] >= 0
    print(f"Metrica: {nm} after the restart = event team in {np.mean(a[m, j] == a[m, 0]):.0%} (n={m.sum()} of {len(a)})")
print("== (b) restart model vs offset")
import os
import numpy as np, pandas as pd, featlib
from common import OUT, atd
from deadlib import dedupe
from restartlib import features_at, restart_model, defends_left
tr = featlib.load_tracking()
print("equipo values", np.unique(tr.equipo, return_counts=True))
play = featlib.play_mask(tr.n_frames)
counts = np.isfinite(tr.xy[..., 0]).sum(1)[play]
team = tr.equipo.astype(np.int8)
xy = dedupe(tr.metros(tr.xy), team)
sign = featlib.attack_sign(tr)
for a, b in featlib.PLAY:
    m = np.zeros(len(sign), bool); m[a:b] = True
    print("half", a, "sign", sign[a], "defends_left(team0)", defends_left(xy, team, m))
clf = restart_model(counts)
df = pd.read_pickle(os.path.join(OUT, "exp025_restart.pkl"))
L, W = float(atd.CAMPO[0]), float(atd.CAMPO[1])
o = df[df.ref >= 0].copy()
for off in (-50, -25, 0, 25, 50, 75, 125):
    X = np.array([features_at(xy, team, e + off, L, W, sign[e] > 0) for e in o.e])
    p = clf.predict_proba(X)[:, 1]
    print(f"offset {off/25:+.0f}s from decoded end: agree {np.mean((p > .5) == o.ref):.0%}")
# at the frame of the first stable control minus 1-2 s
for back in (25, 50):
    f = (o.e + (o.ref_delay * 25).astype(int) - back).values
    X = np.array([features_at(xy, team, int(x), L, W, sign[int(x)] > 0) for x in f])
    p = clf.predict_proba(X)[:, 1]
    print(f"{back/25:.0f}s before the first stable control: agree {np.mean((p > .5) == o.ref):.0%}")
print("== (c, d) case and disagreements")
lab = featlib.labels(tr)
df["model"] = (df.p_restart_A > 0.5).astype(int)
c = df[(df.e > 136500) & (df.e < 136717)].iloc[0]
print("stoppage", int(c.s), int(c.e), "dur", (c.e - c.s) / 25, "s; ball visible during it", lab["ball"][int(c.s):int(c.e)].mean().round(2))
keys = ["n", "depth_mean", "depth_min", "depth_2nd", "depth_max", "own_box", "opp_box", "touchline", "goalline", "edge_space"]
idx = [0, 1, 2, 3, 4, 7, 8, 9, 10, 13]
for off in (-150, -75, 0, 75, 150, 200):
    v = features_at(xy, team, int(c.e) + off, L, W, sign[int(c.e)] > 0)
    print(f"{off/25:+.0f}s H:", " ".join(f"{k}={v[i]:.0f}" for k, i in zip(keys, idx)), "| A:", " ".join(f"{k}={v[14+i]:.0f}" for k, i in zip(keys, idx)))
# ref_touch-based evaluation of model vs v3
vis = lab["ball"]
ft, early = [], []
for e in df.e:
    w = np.where(vis[e:e+250] & (lab["dmin"][e:e+250] < 2.0))[0]
    ft.append(lab["near_team"][e + w[0]] if len(w) else -1); early.append(len(w) > 0 and w[0] < 50)
df["ref_touch"], df["early"] = ft, early
o = df[df.ref_touch >= 0]
print(f"vs first touch (n={len(o)}): v3 {np.mean(o.v3 == o.ref_touch):.0%}, model {np.mean(o.model == o.ref_touch):.0%}")
o = o[o.early]
print(f"first touch within 2 s of the decoded end (n={len(o)}): v3 {np.mean(o.v3 == o.ref_touch):.0%}, model {np.mean(o.model == o.ref_touch):.0%}")
dis = df[df.model != df.v3]
print(f"model disagrees with v3 on {len(dis)} of {len(df)} stoppages; confident (|p-.5|>.3) {np.sum(np.abs(dis.p_restart_A-.5)>.3)}")
for r in ("ref", "ref_touch"):
    d = dis[dis[r] >= 0]
    print(f"  on those, vs {r} (n={len(d)}): model right {np.sum(d.model == d[r])}, v3 right {np.sum(d.v3 == d[r])}")
