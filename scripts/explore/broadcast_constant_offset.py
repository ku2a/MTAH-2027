"""Upper bound of ball recovery from broadcast using a constant offset per half.

broadcast_chamfer.py found the offset is nearly constant within each half (1H ~4014, 2H ~26920:
tactical_frame = broadcast_frame + offset). Here every broadcast frame is mapped with that constant
and kept only if its visible players agree with the tactical players (per-frame chamfer < 1 m),
which drops replays and close-ups.
"""
from common import *

tt = atd.load("tactical"); bb = atd.load("broadcast")
P = np.array([105.3, 68.0], np.float32)
b = np.arange(bb.n_frames)
off = np.where(b < 85000, 4014, 26920)  # halftime cut sits between broadcast ~78k and ~92k
t = b + off
ok = (t >= 0) & (t < tt.n_frames)
txy = tt.xy * P; bxy = bb.xy * P
cham = np.full(bb.n_frames, np.nan)
for i in np.flatnonzero(ok):
    pb = bxy[i][np.isfinite(bxy[i, :, 0])]
    pt = txy[t[i]][np.isfinite(txy[t[i], :, 0])]
    if len(pb) >= 3 and len(pt) >= 3:
        cham[i] = np.median(np.sqrt(((pb[:, None] - pt[None]) ** 2).sum(-1)).min(1))
good = ok & (cham < 1.0)
print("broadcast frames consistent with constant offset: %.3f" % good.mean())
g = np.zeros(tt.n_frames, bool)
for a, z in HALVES:
    g[a:z] = True
bsee = np.zeros(tt.n_frames, bool)
sel = good & bb.balon_visible
bsee[t[sel]] = True
both = sel & tt.balon_visible[np.clip(t, 0, tt.n_frames - 1)]
d = np.hypot(*((tt.balon[t[both]] - bb.balon[both]) * P).T)
print("ball distance both visible (m) pct", np.percentile(d, [25, 50, 75, 90]).round(2))
miss = g & ~tt.balon_visible
print("tactical-missing graded frames: %d, broadcast sees ball on %d (%.3f)" % (miss.sum(), (miss & bsee).sum(), (miss & bsee).mean() / miss.mean()))
print("combined ball visibility graded: %.3f (tactical alone %.3f)" % ((tt.balon_visible | bsee)[g].mean(), tt.balon_visible[g].mean()))
# how long are the remaining gaps?
vis = (tt.balon_visible | bsee)
gaps = []
for a, z in HALVES:
    m = ~vis[a:z]; dd = np.diff(np.r_[0, m.astype(int), 0])
    gaps += list(np.flatnonzero(dd == -1) - np.flatnonzero(dd == 1))
gaps = np.array(gaps)
print("remaining gaps: n=%d median %.1fs, frames in gaps >5s: %.3f of graded" % (len(gaps), np.median(gaps) / 25, gaps[gaps > 125].sum() / g.sum()))
