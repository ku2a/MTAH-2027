"""exp-051 shared pieces: per-frame camera signals of the broadcast and tactical cameras (no video).

    from exp051_camlib import camera_basics, context
    ctx = context()            # v4 cache, v4 decode, masks, halves, ball (metres) -- no raw rows printed
    cam = camera_basics()      # {"bc": {...}, "tc": {...}} aim / zoom / in-frame players, cached in out/explore/exp051

Camera signals per frame (NaN where the homography is missing or the aim falls off the pitch):
  aim     pitch point (m) under the image centre;
  zoom    metres per 100 px at the image centre;
  nin_h / nin_a, cx / cy      players of each team inside the image, centroid (m) of the in-frame players;
  near_c_team                 team of the player closest (in pixels) to the image centre, -1 if none.
Halves and the public window come from the data-derived periods of the v4 cache and featlib constants.
"""
import os

import numpy as np

from rvlib import FPS, ROOT, load_build, decode
from featlib import LO, HI, MARGIN
from hmm3 import episodes
from broadcast_map import (IMAGE_CENTRE, PITCH, TC_HOMOGRAPHY, broadcast_homography_on_tactical,
                           load_homography, pixel_to_pitch)
from mtah_2027 import atd

OUT = os.path.join(ROOT, "out", "explore", "exp051")
os.makedirs(OUT, exist_ok=True)
IMG_W, IMG_H = 1920.0, 1080.0
CAMS = ("bc", "tc")


def context():
    m = load_build("v4")
    n = len(m["bv"])
    pred = decode(m, m["bv"])
    pub = np.zeros(n, bool)
    pub[LO - MARGIN:HI + MARGIN] = True
    half = np.full(n, -1, np.int8)
    for i, (a, b) in enumerate(m["periods"]):
        half[a:b] = i
    tt = atd.load("tactical")
    ball = tt.balon.astype(np.float64) * PITCH
    return dict(m=m, n=n, pred=pred, pub=pub, half=half, ball=ball, bv=m["bv"], play=m["play"],
                live=np.isin(pred, (0, 1)), tt=tt)


def _players_in_frame(H, xy, team, chunk=20000):
    """Per frame: in-image players per team, their centroid (m) and team of the one nearest the centre."""
    n = len(H)
    nin = np.zeros((n, 2), np.float32)
    cen = np.full((n, 2), np.nan, np.float32)
    near = np.full(n, -1, np.int8)
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        h = H[s:e]
        ok_h = np.isfinite(h[:, 0, 0])
        p = xy[s:e].astype(np.float64)                                   # (c, S, 2) normalised pitch
        hom = np.concatenate([p, np.ones(p.shape[:2] + (1,))], -1)       # (c, S, 3)
        uvw = np.einsum("cij,csj->csi", np.nan_to_num(h), np.nan_to_num(hom))
        with np.errstate(invalid="ignore", divide="ignore"):
            uv = uvw[..., :2] / uvw[..., 2:3]
        inside = (ok_h[:, None] & np.isfinite(p[..., 0]) & (uvw[..., 2] > 0) & (uv[..., 0] >= 0) & (uv[..., 0] < IMG_W)
                  & (uv[..., 1] >= 0) & (uv[..., 1] < IMG_H))
        for t in (0, 1):
            nin[s:e, t] = (inside & (team[None] == t)).sum(1)
        cnt = inside.sum(1)
        with np.errstate(invalid="ignore"):
            cen[s:e] = np.where(cnt[:, None] > 0, np.nansum(np.where(inside[..., None], p, 0), 1) / np.maximum(cnt, 1)[:, None], np.nan) * PITCH
        d = np.where(inside, np.hypot(uv[..., 0] - IMAGE_CENTRE[0], uv[..., 1] - IMAGE_CENTRE[1]), np.inf)
        j = np.argmin(d, 1)
        near[s:e] = np.where(np.isfinite(d[np.arange(e - s), j]), team[j], -1)
        nin[s:e][~ok_h] = np.nan
    return nin, cen, near


def camera_basics(ctx=None):
    path = os.path.join(OUT, "cam_basic.npz")
    if os.path.exists(path):
        z = np.load(path)
        return {c: {k[len(c) + 1:]: z[k] for k in z.files if k.startswith(c + "_")} for c in CAMS}
    ctx = ctx or context()
    n, tt = ctx["n"], ctx["tt"]
    team = np.asarray(tt.equipo).astype(np.int8)
    Hb, _ = broadcast_homography_on_tactical(n)
    Ht = load_homography(TC_HOMOGRAPHY, n)
    out = {}
    for c, H in (("bc", Hb), ("tc", Ht)):
        aim = pixel_to_pitch(H, IMAGE_CENTRE)
        aim2 = pixel_to_pitch(H, IMAGE_CENTRE + np.array([100.0, 0.0]))
        zoom = np.hypot(*(aim2 - aim).T)
        ok = np.isfinite(aim[:, 0]) & (aim[:, 0] > -20) & (aim[:, 0] < 125) & (aim[:, 1] > -20) & (aim[:, 1] < 88)
        aim[~ok] = np.nan
        zoom[~ok] = np.nan
        nin, cen, near = _players_in_frame(H, tt.xy, team)
        nin[~ok] = np.nan
        cen[~ok] = np.nan
        near[~ok] = -1
        out[c] = dict(aim=aim.astype(np.float32), zoom=zoom.astype(np.float32), nin=nin, cen=cen, near_c_team=near)
        del H
    np.savez_compressed(path, **{f"{c}_{k}": v for c, d in out.items() for k, v in d.items()})
    return out


def gaps(ctx, min_len=FPS):
    """Real ball gaps inside the play periods (start, end) with length >= min_len."""
    return [(a, b) for a, b in episodes(~ctx["bv"] & ctx["play"]) if b - a >= min_len]
