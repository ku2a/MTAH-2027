"""exp-024 (N3/Q7/T8): does the tactical camera (per-frame homography) locate the ball along the pitch?
The operator keeps the ball roughly centred horizontally, so the ball should lie near the image's
central vertical line. Ball positions of the visible frames are the labels (tracking, not GT).
  A. where the ball sits in the image (pitch -> image with the homography)
  B. simple estimators of the ball's pitch x: image centre, central vertical line (at the players'
     y), camera lag, player centroid
  C. GBM regressor (camera + player geometry -> ball x, y), out-of-fold by 5-min blocks
  D. same errors on the frames next to a ball gap (proxy of what happens inside gaps)
Aggregates only. Run from the repo root:
    uv run python scripts/explore/exp024_camera_ball.py
"""
import os
import warnings

import numpy as np
import pandas as pd

import featlib
from common import HALVES, LO, HI
from mtah_2027 import atd

FPS = 25
L, W = float(atd.CAMPO[0]), float(atd.CAMPO[1])
OUT = os.path.join(featlib.OUT, "camera_ball.npz")

tr = featlib.load_tracking()
n = tr.n_frames
t = pd.read_csv(os.path.join(atd.source_dir("tactical"), "BAR-ATH_tactical_homography.csv"))
H = t[[f"h{r}{c}" for r in range(3) for c in range(3)]].values.reshape(-1, 3, 3)
Hinv = np.linalg.inv(H)


def to_pitch(u, v):
    p = Hinv @ np.array([u, v, 1.0])
    return p[:, 0] / p[:, 2] * L, p[:, 1] / p[:, 2] * W


play = np.zeros(n, bool)
for a, b in HALVES:
    play[a:b] = True
bv = tr.balon_visible
ball = tr.metros(tr.balon)
m = play & bv

# ---------------------------------------------------------------- A. ball in the image
bn = np.c_[tr.balon, np.ones(n)]
q = np.einsum("nij,nj->ni", H, np.nan_to_num(bn))
u, v = q[:, 0] / q[:, 2], q[:, 1] / q[:, 2]
print("A. ball in the image (ball-visible play frames), 1920x1080")
print("   u (horizontal) pct 5/25/50/75/95:", np.percentile(u[m], [5, 25, 50, 75, 95]).round(0))
print("   v (vertical)   pct 5/25/50/75/95:", np.percentile(v[m], [5, 25, 50, 75, 95]).round(0))
print(f"   |u-960| < 200 px: {np.mean(np.abs(u[m] - 960) < 200):.0%}, < 400 px: {np.mean(np.abs(u[m] - 960) < 400):.0%}")

# ---------------------------------------------------------------- B. simple estimators
cx, cy = to_pitch(960, 540)
tx, ty = to_pitch(960, 0)      # top of the central vertical line (far side)
bx, by = to_pitch(960, 1080)   # bottom (near side)
lx, _ = to_pitch(0, 540)
rx, _ = to_pitch(1920, 540)
width = rx - lx
xy = tr.metros(tr.xy)
cen = np.nanmean(xy, 1)
# central vertical line evaluated at the players' mean y: x = tx + (bx - tx) * (y - ty) / (by - ty)
with np.errstate(invalid="ignore", divide="ignore"):
    frac = np.clip((cen[:, 1] - ty) / (by - ty), 0, 1)
line_x = tx + (bx - tx) * frac


def err(est, mask, comp=0):
    e = np.abs(est[mask] - ball[mask, comp])
    return np.nanmedian(e), np.nanpercentile(e, 90)


print("\nB. ball x estimators, |error| in m (median / p90), ball-visible play frames")
for name, est in (("image centre", cx), ("central vertical line at players' y", line_x), ("player centroid", cen[:, 0])):
    print(f"   {name:<38} {err(est, m)[0]:5.1f} / {err(est, m)[1]:5.1f}")
for lag in (12, 25, 50):
    sh = np.r_[cx[lag:], np.full(lag, np.nan)]
    print(f"   image centre {lag / FPS:+.1f} s later (camera lag)     {err(sh, m)[0]:5.1f} / {err(sh, m)[1]:5.1f}")
print(f"   corr(image centre x, ball x) {np.corrcoef(cx[m], ball[m, 0])[0, 1]:.3f}; "
      f"corr(centroid x, ball x) {np.corrcoef(cen[m, 0], ball[m, 0])[0, 1]:.3f}")
print(f"   visible width at mid-height pct 5/50/95: {np.percentile(width[play], [5, 50, 95]).round(0)} m; "
      f"ball inside the horizontal field of view: {np.mean((ball[m, 0] > lx[m]) & (ball[m, 0] < rx[m])):.0%}")

# ---------------------------------------------------------------- C. regressor
vel = np.gradient(cx) * FPS
feats = {
    "cx": cx, "cy": cy, "tx": tx, "bx": bx, "line_x": line_x, "width": width,
    "pan_v": pd.Series(vel).rolling(FPS, center=True, min_periods=1).mean().values,
    "cx_fut1": np.r_[cx[FPS:], np.full(FPS, np.nan)], "cx_past1": np.r_[np.full(FPS, np.nan), cx[:-FPS]],
    "cen_x": cen[:, 0], "cen_y": cen[:, 1],
}
for k, side in (("h", tr.es_local), ("a", tr.es_visitante)):
    c = np.nanmean(xy[:, side], 1)
    feats[f"cen{k}_x"], feats[f"cen{k}_y"] = c[:, 0], c[:, 1]
# players inside the camera view: centroid of the visible ones near the central line
dx = np.abs(xy[..., 0] - line_x[:, None])
near = np.where(dx < 10, xy[..., 0], np.nan)
with warnings.catch_warnings():
    warnings.simplefilter("ignore", RuntimeWarning)
    feats["near_line_x"] = np.nanmean(near, 1)
    feats["near_line_y"] = np.nanmean(np.where(dx < 10, xy[..., 1], np.nan), 1)
    feats["n_near_line"] = np.sum(dx < 10, 1).astype(float)
X = np.column_stack(list(feats.values())).astype(np.float32)

from sklearn.ensemble import HistGradientBoostingRegressor  # noqa: E402

blocks = np.arange(n) // (5 * 60 * FPS)
fold = (np.random.default_rng(0).permutation(blocks.max() + 1) % 5)[blocks]
pub = np.zeros(n, bool)
pub[LO - 1500:HI + 1500] = True
sub = np.zeros(n, bool)
sub[::5] = True
est = np.full((n, 2), np.nan, np.float32)
for k in range(5):
    trn = np.flatnonzero(m & sub & ~pub & (fold != k))
    te = np.flatnonzero(play & (fold == k))
    for j in range(2):
        r = HistGradientBoostingRegressor(max_iter=300, random_state=0).fit(X[trn], ball[trn, j])
        est[te, j] = r.predict(X[te])
noc = [i for i, k in enumerate(feats) if k in ("cen_x", "cen_y", "cenh_x", "cenh_y", "cena_x", "cena_y")]
est_nocam = np.full(n, np.nan, np.float32)
for k in range(5):
    trn = np.flatnonzero(m & sub & ~pub & (fold != k))
    te = np.flatnonzero(play & (fold == k))
    r = HistGradientBoostingRegressor(max_iter=300, random_state=0).fit(X[trn][:, noc], ball[trn, 0])
    est_nocam[te] = r.predict(X[te][:, noc])
print("\nC. GBM regressor, out-of-fold (5-min blocks), |error| in m (median / p90)")
print(f"   ball x, camera + players   {err(est[:, 0], m)[0]:5.1f} / {err(est[:, 0], m)[1]:5.1f}")
print(f"   ball x, players only       {err(est_nocam, m)[0]:5.1f} / {err(est_nocam, m)[1]:5.1f}")
print(f"   ball y, camera + players   {err(est[:, 1], m, 1)[0]:5.1f} / {err(est[:, 1], m, 1)[1]:5.1f}")

# ---------------------------------------------------------------- D. next to gaps
starts = np.flatnonzero(bv[:-1] & ~bv[1:]) + 1      # first missing frame
ends = np.flatnonzero(~bv[:-1] & bv[1:]) + 1        # first visible frame again
edge = np.zeros(n, bool)
for g in starts:
    edge[max(g - FPS, 0):g] = True                  # last second before the ball disappears
for g in ends:
    edge[g:g + FPS] = True                          # first second after it comes back
me = m & edge
print(f"\nD. frames within 1 s of a ball gap ({me.sum()} frames), |error| in m (median / p90)")
for name, e_ in (("image centre", cx), ("central line at players' y", line_x), ("player centroid", cen[:, 0]),
                 ("GBM camera + players", est[:, 0]), ("GBM players only", est_nocam)):
    print(f"   {name:<28} {err(e_, me)[0]:5.1f} / {err(e_, me)[1]:5.1f}")
# coarse third of the pitch (back / middle / front) from the estimate
third = lambda x: np.digitize(x, [L / 3, 2 * L / 3])  # noqa: E731
for name, e_ in (("image centre", cx), ("GBM camera + players", est[:, 0]), ("GBM players only", est_nocam)):
    print(f"   third of the pitch right ({name}): all {np.mean(third(e_[m]) == third(ball[m, 0])):.0%}, "
          f"near gaps {np.mean(third(e_[me]) == third(ball[me, 0])):.0%}")
np.savez_compressed(OUT, est_x=est[:, 0], est_y=est[:, 1], cam_x=cx, line_x=line_x, width=width)
print(f"\nsaved {OUT}")
