"""exp-034: Step 1 and Step 2 - Offsets by code, merged ball, and ball feature computation.

Outputs:
  - out/explore/exp034/offsets.json
  - out/explore/exp034/merged_ball.npz
  - out/explore/exp034/features/ (14 families: 9 copied ball-free + 5 recomputed ball)
"""
import copy
import json
import os
import shutil
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "scripts", "explore"))
sys.path.insert(0, os.path.join(ROOT, "src"))

import numpy as np
import pandas as pd
from mtah_2027 import atd
from common import LO, HI, HALVES
import featlib

OUT_DIR = os.path.join(ROOT, "out", "explore", "exp034")
FEAT_DIR = os.path.join(OUT_DIR, "features")
os.makedirs(FEAT_DIR, exist_ok=True)

BALL_FREE = [
    "goalside", "shape", "convergence", "graph_intra",
    "space", "leadlag", "sync", "tda", "multiscale"
]
BALL_FAMILIES = [
    "ball_pressure", "ball_structure", "ball_space",
    "ball_graph", "ball_motion"
]

def find_half_offset(b_sample_frames, txy, bxy, cand_min, cand_max, coarse_step=5):
    """Find constant offset between tactical and broadcast frames via player Chamfer distance."""
    valid_frames = []
    for bf in b_sample_frames:
        pb = bxy[bf][np.isfinite(bxy[bf, :, 0])]
        if len(pb) >= 4:
            valid_frames.append((bf, pb))
    
    # Coarse search
    cands_coarse = np.arange(cand_min, cand_max + 1, coarse_step)
    cost_coarse = np.zeros(len(cands_coarse))
    for bf, pb in valid_frames:
        t_idx = np.clip(bf + cands_coarse, 0, len(txy) - 1)
        T = txy[t_idx]
        d = np.sqrt(((pb[None, :, None, :] - T[:, None, :, :]) ** 2).sum(-1)).min(2)
        cost_coarse += np.median(d, 1)
    
    best_coarse = cands_coarse[np.argmin(cost_coarse)]
    
    # Fine search around best coarse
    cands_fine = np.arange(best_coarse - coarse_step * 2, best_coarse + coarse_step * 2 + 1)
    cost_fine = np.zeros(len(cands_fine))
    for bf, pb in valid_frames:
        t_idx = np.clip(bf + cands_fine, 0, len(txy) - 1)
        T = txy[t_idx]
        d = np.sqrt(((pb[None, :, None, :] - T[:, None, :, :]) ** 2).sum(-1)).min(2)
        cost_fine += np.median(d, 1)
        
    best_fine = int(cands_fine[np.argmin(cost_fine)])
    best_chamfer = float(np.min(cost_fine) / len(valid_frames))
    return best_fine, best_chamfer, len(valid_frames)

def compute_gaps(vis_mask, halves):
    gaps = []
    for a, z in halves:
        m = ~vis_mask[a:z]
        dd = np.diff(np.r_[0, m.astype(int), 0])
        gaps += list(np.flatnonzero(dd == -1) - np.flatnonzero(dd == 1))
    return np.array(gaps)

def main():
    t0 = time.time()
    print("=== Step 1: Loading trackings & computing offsets ===", flush=True)
    tt = atd.load("tactical")
    bb = atd.load("broadcast")
    P = np.array([105.3, 68.0], np.float32)
    txy = np.nan_to_num(tt.xy * P, nan=1e4)
    bxy = bb.xy * P

    # Derive offsets algorithmically
    samples_1h = np.arange(15000, 75000, 500)
    off_1h, cham_1h, n_1h = find_half_offset(samples_1h, txy, bxy, 3000, 5000, coarse_step=5)
    print(f"1st half offset: {off_1h} (chamfer {cham_1h:.3f} m, {n_1h} frames)", flush=True)

    samples_2h = np.arange(95000, 155000, 500)
    off_2h, cham_2h, n_2h = find_half_offset(samples_2h, txy, bxy, 25000, 29000, coarse_step=5)
    print(f"2nd half offset: {off_2h} (chamfer {cham_2h:.3f} m, {n_2h} frames)", flush=True)

    offsets_info = {
        "offset_1h": off_1h,
        "offset_2h": off_2h,
        "chamfer_1h_m": round(cham_1h, 4),
        "chamfer_2h_m": round(cham_2h, 4),
    }
    offsets_path = os.path.join(OUT_DIR, "offsets.json")
    with open(offsets_path, "w") as f:
        json.dump(offsets_info, f, indent=2)
    print(f"Saved offsets to {offsets_path}", flush=True)

    print("\n=== Step 2: Merging ball and computing diagnostics ===", flush=True)
    t_frames = np.arange(tt.n_frames)
    b_frames = np.full(tt.n_frames, -1, int)
    b_frames[:HALVES[0][1]] = t_frames[:HALVES[0][1]] - off_1h
    b_frames[HALVES[1][0]:] = t_frames[HALVES[1][0]:] - off_2h

    valid_b = (b_frames >= 0) & (b_frames < bb.n_frames)

    # Disagreement on jointly visible frames
    both = valid_b & tt.balon_visible & bb.balon_visible[np.clip(b_frames, 0, bb.n_frames - 1)]
    d_both = np.hypot(*((tt.balon[both] - bb.balon[b_frames[both]]) * P).T)
    pct_d = np.percentile(d_both, [25, 50, 75, 90]).round(3)
    p_gt5 = float(np.mean(d_both > 5.0))
    print(f"Jointly visible frames: {both.sum()}", flush=True)
    print(f"Disagreement (m) p25: {pct_d[0]}, median: {pct_d[1]}, p75: {pct_d[2]}, p90: {pct_d[3]}", flush=True)
    print(f"Disagreement > 5.0 m: {p_gt5:.1%} ({np.sum(d_both > 5.0)} frames)", flush=True)

    # Broadcast ball within pitch +- 5m
    b_ball_m = bb.balon[np.clip(b_frames, 0, bb.n_frames - 1)] * P
    in_pitch = (valid_b & 
                (b_ball_m[:, 0] >= -5.0) & (b_ball_m[:, 0] <= P[0] + 5.0) & 
                (b_ball_m[:, 1] >= -5.0) & (b_ball_m[:, 1] <= P[1] + 5.0))

    # Candidate frames where tactical ball is missing and broadcast provides valid ball
    cand = ~tt.balon_visible & valid_b & bb.balon_visible[np.clip(b_frames, 0, bb.n_frames - 1)] & in_pitch

    # Strict version: only runs of >= 5 consecutive frames
    s_c = pd.Series(cand)
    cand_run_len = s_c.groupby(s_c.ne(s_c.shift()).cumsum()).transform("size").values
    cand_strict = cand & (cand_run_len >= 5)

    # Construct merged ball array
    merged_balon = tt.balon.copy()
    merged_balon[cand] = bb.balon[b_frames[cand]]
    merged_vis = np.isfinite(merged_balon[:, 0])

    strict_balon = tt.balon.copy()
    strict_balon[cand_strict] = bb.balon[b_frames[cand_strict]]
    strict_vis = np.isfinite(strict_balon[:, 0])

    # Visibility shares in graded halves
    graded = np.zeros(tt.n_frames, bool)
    for a, b in HALVES:
        graded[a:b] = True
    n_graded = graded.sum()

    vis_tact = float(tt.balon_visible[graded].mean())
    vis_merged = float(merged_vis[graded].mean())
    vis_strict = float(strict_vis[graded].mean())
    added_merged = int((cand & graded).sum())
    added_strict = int((cand_strict & graded).sum())

    print(f"Graded frames visible: tactical = {vis_tact:.3%} ({tt.balon_visible[graded].sum()})", flush=True)
    print(f"Graded frames visible: merged   = {vis_merged:.3%} ({merged_vis[graded].sum()}) [+{added_merged}]", flush=True)
    print(f"Graded frames visible: strict   = {vis_strict:.3%} ({strict_vis[graded].sum()}) [+{added_strict}]", flush=True)

    # Gap statistics
    gaps_tact = compute_gaps(tt.balon_visible, HALVES)
    gaps_merged = compute_gaps(merged_vis, HALVES)
    gaps_strict = compute_gaps(strict_vis, HALVES)

    print(f"Gaps (tactical): n={len(gaps_tact)}, median={np.median(gaps_tact)/25:.2f}s, p90={np.percentile(gaps_tact, 90)/25:.2f}s", flush=True)
    print(f"Gaps (merged):   n={len(gaps_merged)}, median={np.median(gaps_merged)/25:.2f}s, p90={np.percentile(gaps_merged, 90)/25:.2f}s", flush=True)
    print(f"Gaps (strict):   n={len(gaps_strict)}, median={np.median(gaps_strict)/25:.2f}s, p90={np.percentile(gaps_strict, 90)/25:.2f}s", flush=True)

    # Public window diagnostics
    win = np.zeros(tt.n_frames, bool)
    win[LO:HI] = True
    win_tact_vis = float(tt.balon_visible[win].mean())
    win_merged_vis = float(merged_vis[win].mean())
    win_new_frames = int((cand & win).sum())
    win_share_of_new = float(win_new_frames / max(1, added_merged))
    print(f"Public window vis: tactical={win_tact_vis:.3%}, merged={win_merged_vis:.3%}", flush=True)
    print(f"Public window new frames: {win_new_frames} (share of newly visible: {win_share_of_new:.3%})", flush=True)

    # Save merged ball and masks
    merged_ball_path = os.path.join(OUT_DIR, "merged_ball.npz")
    np.savez_compressed(
        merged_ball_path,
        balon=merged_balon,
        balon_strict=strict_balon,
        cand=cand,
        cand_strict=cand_strict,
        disagree_pcts=pct_d,
        disagree_gt5=np.array(p_gt5),
    )
    print(f"Saved merged ball to {merged_ball_path}", flush=True)

    print("\n=== Step 3: Copying ball-free features & computing ball features ===", flush=True)
    # Copy 9 ball-free families
    SRC_FEAT = os.path.join(ROOT, "out", "explore", "features")
    for fam in BALL_FREE:
        src_path = os.path.join(SRC_FEAT, f"{fam}.npz")
        dst_path = os.path.join(FEAT_DIR, f"{fam}.npz")
        shutil.copy2(src_path, dst_path)
    print(f"Copied {len(BALL_FREE)} ball-free families to {FEAT_DIR}", flush=True)

    # Monkeypatch featlib
    merged_tr = copy.copy(tt)
    merged_tr.balon = merged_balon
    featlib._TR = merged_tr
    featlib.FEAT_DIR = FEAT_DIR

    # Load fb_ball.py prefix
    fb_script_path = os.path.join(ROOT, "scripts", "explore", "fb_ball.py")
    with open(fb_script_path, "r") as f:
        fb_src = f.read()

    split_token = 'if "--cached" in sys.argv:'
    if split_token not in fb_src:
        raise RuntimeError("Could not find split token in fb_ball.py")
    fb_prefix = fb_src.split(split_token)[0]

    ns = {
        "__file__": fb_script_path,
        "__name__": "__main__",
        "sys": sys,
        "os": os,
    }
    print("Executing fb_ball.py prefix with merged ball tracking...", flush=True)
    exec(fb_prefix, ns)

    print("Computing 5 ball families...", flush=True)
    t_feat = time.time()
    fams = ns["compute_families"]()
    for fam_name, (Xf, names) in fams.items():
        featlib.save_family(fam_name, Xf, names)
        print(f"  saved {fam_name}: shape {Xf.shape}, {len(names)} features", flush=True)
    print(f"Ball families computed and saved in {time.time() - t_feat:.1f}s", flush=True)

    # Verify all 14 files exist
    all_fams = BALL_FREE + BALL_FAMILIES
    missing = [fam for fam in all_fams if not os.path.exists(os.path.join(FEAT_DIR, f"{fam}.npz"))]
    if missing:
        raise RuntimeError(f"Missing feature families: {missing}")
    print(f"Verified all {len(all_fams)} families present in {FEAT_DIR}!", flush=True)
    print(f"Total step completed in {time.time() - t0:.1f}s", flush=True)

if __name__ == "__main__":
    main()
