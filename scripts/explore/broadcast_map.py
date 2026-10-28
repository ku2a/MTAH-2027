"""BR5: per-frame map from the tactical timeline to the broadcast one (constant offset per half, exp-034).

    from broadcast_map import tactical_to_broadcast, broadcast_homography_on_tactical
    b = tactical_to_broadcast(n)                # (n,) broadcast frame or -1 outside the graded halves
    H, valid = broadcast_homography_on_tactical(n)   # (n, 3, 3) NaN where invalid / unmapped; (n,) bool

Offsets come from out/explore/exp034/offsets.json (derived by code in exp034_offsets_and_features.py).
"""
import json
import os

import numpy as np
import pandas as pd

from common import HALVES

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OFFSETS = os.path.join(ROOT, "out", "explore", "exp034", "offsets.json")
BC_HOMOGRAPHY = os.path.join(ROOT, "data", "broadcast", "broadcast", "BAR-ATH_broadcast_homography.csv")
TC_HOMOGRAPHY = os.path.join(ROOT, "data", "tactical", "tactical", "BAR-ATH_tactical_homography.csv")
PITCH = np.array([105.3, 68.0])
IMAGE_CENTRE = np.array([960.0, 540.0])


def load_homography(path, n=None):
    """(n, 3, 3) matrices (NaN where invalid) mapping normalised pitch -> pixels."""
    df = pd.read_csv(path)
    n = n or int(df.frame.max()) + 1
    H = np.full((n, 3, 3), np.nan)
    ok = df.valid.values.astype(bool) & (df.frame.values < n)
    H[df.frame.values[ok]] = df[[f"h{i}{j}" for i in range(3) for j in range(3)]].values[ok].reshape(-1, 3, 3)
    return H


def tactical_to_broadcast(n):
    off = json.load(open(OFFSETS))
    b = np.full(n, -1)
    for (lo, hi), o in zip(HALVES, (off["offset_1h"], off["offset_2h"])):
        b[lo:hi] = np.arange(lo, hi) - o
    return b


def broadcast_homography_on_tactical(n):
    Hb = load_homography(BC_HOMOGRAPHY)
    b = tactical_to_broadcast(n)
    k = (b >= 0) & (b < len(Hb))
    H = np.full((n, 3, 3), np.nan)
    H[k] = Hb[b[k]]
    return H, np.isfinite(H[:, 0, 0])


def pixel_to_pitch(H, px=IMAGE_CENTRE):
    """Pixel -> pitch metres for every frame (NaN where H is missing)."""
    out = np.full((len(H), 2), np.nan)
    ok = np.isfinite(H[:, 0, 0])
    v = np.linalg.inv(H[ok]) @ np.r_[px, 1.0]
    out[ok] = v[:, :2] / v[:, 2:3] * PITCH
    return out
