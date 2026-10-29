"""Geometry at the DFL provider possession switches (H<->A with the ball alive on both sides):
ball speed recomputed from positions (5-frame mean, m/s; the provider S is km/h and unreliable for
the ball), distance from the ball to the nearest player of the new / old team. Checks that the label
switches at contact/control by the new team, not at the pass. Aggregates over the 7 matches.
    uv run python scripts/explore/dfl_switch_check.py
"""
import numpy as np
from dfl_lib import MATCHES, load_game
rows = []
for gid in MATCHES:
    g = load_game(gid)
    b = g.ball.astype(np.float64)
    v = np.r_[0, np.linalg.norm(np.diff(b, axis=0), axis=1) * 25]
    v = np.convolve(v, np.ones(5) / 5, "same")
    alive = g.status == 1
    ch = np.flatnonzero((g.poss[1:] != g.poss[:-1]) & alive[1:] & alive[:-1]) + 1
    ch = ch[(ch > 30) & (ch < len(v) - 30)]
    for f in ch:
        new = 0 if g.poss[f] == 1 else 1
        d = np.linalg.norm(g.xy[f-25:f+26] - b[f-25:f+26, None], axis=2)
        dn = np.nanmin(d[:, g.team == new], 1); do = np.nanmin(d[:, g.team != new], 1)
        rows.append((v[f], dn[25], do[25], dn[20], dn[30], g.ball_z[f],
                     np.argmax(dn[25:] < 1.5) if (dn[25:] < 1.5).any() else 99))
    del g
r = np.array(rows)
print("n", len(r))
for i, name in enumerate(["ball speed m/s (5fr mean)", "new-team dist at f", "old-team dist at f", "new dist f-5", "new dist f+5", "ball z", "frames until new<1.5m"]):
    print(f"{name:28s} p25 {np.percentile(r[:,i],25):6.2f} p50 {np.median(r[:,i]):6.2f} p75 {np.percentile(r[:,i],75):6.2f}")
print("share new-team within 1.5 m at f:", (r[:,1] < 1.5).mean().round(3), " within 3 m:", (r[:,1] < 3).mean().round(3))
