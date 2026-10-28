"""exp-034: Build v4 model using merged broadcast ball and features.

Patches featlib._TR and featlib.FEAT_DIR, executes ms.build("v4"),
runs native harness, and caches output arrays in out/explore/exp034/v4_merged_cache.npz.
"""
import copy
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "scripts", "explore"))
sys.path.insert(0, os.path.join(ROOT, "src"))

import numpy as np
from mtah_2027 import atd
import featlib

OUT_DIR = os.path.join(ROOT, "out", "explore", "exp034")
CACHE_FILE = os.path.join(OUT_DIR, "v4_merged_cache.npz")

def main():
    t0 = time.time()
    print("=== Step 3: Building v4 with merged ball ===", flush=True)

    # 1. Load tactical tracking and merged ball
    tt = atd.load("tactical")
    merged_ball_path = os.path.join(OUT_DIR, "merged_ball.npz")
    z = np.load(merged_ball_path)
    merged_balon = z["balon"]

    # 2. Patch tracking with merged ball
    merged_tr = copy.copy(tt)
    merged_tr.balon = merged_balon

    featlib._TR = merged_tr
    featlib.FEAT_DIR = os.path.abspath(os.path.join(OUT_DIR, "features"))
    print(f"Patched featlib._TR (balon visible {merged_tr.balon_visible.sum()} frames)", flush=True)
    print(f"Patched featlib.FEAT_DIR to {featlib.FEAT_DIR}", flush=True)

    # 3. Build v4
    import make_submission as ms
    print("Running ms.build('v4')...", flush=True)
    m = ms.build("v4")
    ctx = m["ctx"]

    # 4. Save cache
    np.savez_compressed(
        CACHE_FILE,
        p_free=m["p_free"],
        p_both=m["p_both"],
        p_vis=m["p_vis"],
        p_dead=m["p_dead"],
        ball_out=m["ball_out"],
        temp=np.array(m["temp"]),
        periods=np.array(m["periods"]),
        prior=np.array(ctx.prior),
    )
    print(f"Saved merged v4 cache to {CACHE_FILE}", flush=True)

    # 5. Native harness evaluation on merged masks
    print("\n--- Native harness on merged masks ---", flush=True)
    res = ctx.harness({"bc_merged_native": lambda v: ms.decode(m, v)})

    print(f"\nBuild & native harness completed in {time.time() - t0:.1f}s", flush=True)

if __name__ == "__main__":
    main()
