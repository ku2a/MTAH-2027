"""exp-025 (D-T9), step 2: restart-team model trained on Metrica (restartlib). Leave-one-game-out
accuracy on Metrica, then applied at the end of every v3 stoppage of our match (no GT: compared with
the team of the first stable control after the stoppage, as exp025_restart_rules.py).
    uv run python scripts/explore/exp025b_restart_model.py
"""
import os

import numpy as np
import pandas as pd

import featlib
from common import OUT, atd
from deadlib import dedupe
from metrica_lib import load_game
from restartlib import features_at, restart_model, training_set

tr = featlib.load_tracking()
play = featlib.play_mask(tr.n_frames)
counts = np.isfinite(tr.xy[..., 0]).sum(1)[play]

# leave-one-game-out on Metrica (clean and camera-truncated test games)
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
sets = {gid: training_set(load_game(gid), counts, np.random.default_rng(gid)) for gid in (1, 2, 3)}
for gid in (1, 2, 3):
    Xtr = np.concatenate([sets[k][0] for k in sets if k != gid])
    ytr = np.concatenate([sets[k][1] for k in sets if k != gid])
    clf = HistGradientBoostingClassifier(max_iter=200, max_depth=4, random_state=0).fit(Xtr, ytr)
    X, y, _ = sets[gid]
    n = len(y) // 2
    p = clf.predict_proba(X)[:, 1]
    clean = np.arange(len(y)) < n
    off0 = np.zeros(len(y), bool)
    off0[::10] = True                            # offset 0, original orientation
    print(f"Metrica LOGO game {gid}: acc clean {np.mean((p[clean] > .5) == y[clean]):.0%}, "
          f"camera-truncated {np.mean((p[~clean] > .5) == y[~clean]):.0%}, at the restart frame {np.mean((p[off0] > .5) == y[off0]):.0%} "
          f"(n restarts {n // 10})")

clf = restart_model(counts)
df = pd.read_pickle(os.path.join(OUT, "exp025_restart.pkl"))
team = tr.equipo.astype(np.int8)
xy = dedupe(tr.metros(tr.xy), team)
sign = featlib.attack_sign(tr)
L, W = float(atd.CAMPO[0]), float(atd.CAMPO[1])
# our team 0 = H; H defends x = 0 when it attacks +x (sign = +1)
X = np.array([features_at(xy, team, e, L, W, sign[e] > 0) for e in df.e])
df["p_restart_A"] = clf.predict_proba(X)[:, 1]
df["model"] = (df.p_restart_A > 0.5).astype(int)
df.to_pickle(os.path.join(OUT, "exp025_restart.pkl"))
o = df[df.ref >= 0]
conf = np.abs(o.p_restart_A - 0.5) > 0.3
print(f"\nour match, {len(o)} stoppages with a reference: v3 agrees {np.mean(o.v3 == o.ref):.0%}, "
      f"restart model {np.mean(o.model == o.ref):.0%}; confident (|p-0.5|>0.3) n={conf.sum()}: model {np.mean(o.model[conf] == o.ref[conf]):.0%}, v3 {np.mean(o.v3[conf] == o.ref[conf]):.0%}")
bad = o[o.v3 != o.ref]
print(f"where v3 disagrees with the reference (n={len(bad)}): model right {np.sum(bad.model == bad.ref)}")
c = df[(df.e > 136500) & (df.e < 136717)]
print("case 136717: ref", c.ref.tolist(), "v3", c.v3.tolist(), "P(A restarts)", c.p_restart_A.round(2).tolist())
