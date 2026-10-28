"""exp-024b: do the camera-based ball estimates (exp024_camera_ball.py) improve the ball-free team model?
P_free (FREE families, as in make_submission) vs P_free + camera features (estimated ball x/y, image
centre x, visible width, and the estimate relative to each team's centroid in its attack direction).
One seed, out of fold; pseudo-label AUC (no GT) plus the read-only GT accuracy of hmmlib.Ctx.scores.
    uv run python scripts/explore/exp024b_camera_pfree.py
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import numpy as np  # noqa: E402
import featlib  # noqa: E402
import make_submission as ms  # noqa: E402
from hmmlib import Ctx  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

FPS = 25
tr = featlib.load_tracking()
z = np.load(os.path.join(featlib.OUT, "camera_ball.npz"))
xy = tr.metros(tr.xy)
cen = {k: np.nanmean(xy[:, s], 1) for k, s in (("h", tr.es_local), ("a", tr.es_visitante))}
cam = np.column_stack([
    z["est_x"], z["est_y"], z["cam_x"], z["width"],
    z["est_x"] - cen["h"][:, 0], z["est_x"] - cen["a"][:, 0],
    np.hypot(z["est_x"] - cen["h"][:, 0], z["est_y"] - cen["h"][:, 1]),
    np.hypot(z["est_x"] - cen["a"][:, 0], z["est_y"] - cen["a"][:, 1]),
]).astype(np.float32)
# distance from the estimate to the closest player of each team
for side in (tr.es_local, tr.es_visitante):
    d = np.hypot(xy[:, side, 0] - z["est_x"][:, None], xy[:, side, 1] - z["est_y"][:, None])
    cam = np.c_[cam, np.nanmin(np.where(np.isfinite(d), d, np.inf), 1).astype(np.float32)]
cam[~np.isfinite(cam)] = np.nan

ctx = Ctx()
X_free, _ = featlib.load_families(ms.FREE)
p0 = ctx.oof(X_free, seed=0)
p1 = ctx.oof(np.c_[X_free, cam], seed=0)
p2 = ctx.oof(cam, seed=0)
ctx.scores(p0, "P_free (v3 families)")
ctx.scores(p1, "P_free + camera features")
ctx.scores(p2, "camera features only")
# frames next to a ball gap (proxy for inside the gaps): pseudo-label AUC there
bv, lab = ctx.bv, ctx.lab
edge = np.zeros(len(bv), bool)
for g in np.flatnonzero(bv[:-1] & ~bv[1:]) + 1:
    edge[max(g - 2 * FPS, 0):g] = True
for g in np.flatnonzero(~bv[:-1] & bv[1:]) + 1:
    edge[g:g + 2 * FPS] = True
mm = lab["train"] & edge
y = lab["team"][mm] == 1
for nm, p in (("P_free", p0), ("P_free + camera", p1)):
    print(f"  near gaps (2 s, n={mm.sum()}): {nm:<16} AUC {roc_auc_score(y, p[mm]):.3f} acc {np.mean((p[mm] > .5) == y):.3f}")
np.savez_compressed(os.path.join(featlib.OUT, "exp024b_oof.npz"), P_free=p0, P_free_cam=p1)
