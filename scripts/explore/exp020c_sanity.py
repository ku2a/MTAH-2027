"""exp-020c: no-GT plausibility of the joint decoder's D on the full match (is 45% D credible?).
    uv run python scripts/explore/exp020c_sanity.py
"""
from exp020_hmm3 import *  # noqa: F403

D_SPELL = dict(temp_d=0.3, min_dead_s=4.0, stops_per_min=1.0, mean_dead_s=15.0, bias=-0.5)
p = joint(ctx.bv, HALVES, **D_SPELL)
np.save(os.path.join(OUT, "exp020_joint_full.npy"), p)
graded = np.zeros(N, bool)
for a, b in HALVES:
    graded[a:b] = True
play = ctx.play
isd = p == D
bvis = ctx.bv
bmm = np.where(np.isfinite(bm), bm, np.nan)
bspd = np.hypot(*np.gradient(bmm, axis=0).T) * FPS
bspd = pd.Series(bspd).rolling(5, center=True, min_periods=1).median().values
ctrl = ctx.lab["confident"] & bvis
fast_ball = bvis & (bspd > 8) & (bspd < 40)
print("no-GT checks (play frames of both halves, real ball):")
print(f"  D share: all {isd[play].mean():.3f} | ball visible {isd[play & bvis].mean():.3f} | ball missing {isd[play & ~bvis].mean():.3f}")
print(f"  D in clear-control frames (player < 1.5 m for >= 12 frames, ball visible): {isd[play & ctrl].mean():.3f}")
print(f"  D while the ball travels 8-40 m/s (passes/shots; should be ~0): {isd[play & fast_ball].mean():.3f}")
print(f"  D while the ball is visibly > 1 m outside the pitch (should be ~1): {isd[play & bvis & out_raw].mean():.3f}")
wh = ctx.F.whistles
after = np.zeros(N, bool)
for f in wh:
    after[f + 2 * FPS:f + 8 * FPS] = True
print(f"  D 2-8 s after a strong whistle: {isd[play & after].mean():.3f}  (n whistles {len(wh)})")
print(f"  read-only public window: predicted D share {isd[LO:HI].mean():.3f} vs GT {np.mean(gt[LO:HI] == D):.3f}")
blk = [(s, min(s + BLOCK, b)) for a, b in PLAY for s in range(a, b, BLOCK)]
print("  D share per 5-min block: " + " ".join(f"{isd[s:e].mean():.2f}" for s, e in blk))
print("  ball visibility per block: " + " ".join(f"{bvis[s:e].mean():.2f}" for s, e in blk))
d = np.array([b - a for a, b in episodes(isd & play)]) / FPS
print(f"  stoppages: {len(d)}, duration p10/50/90 {np.percentile(d, [10, 50, 90]).round(1)} s, > 60 s: {np.sum(d > 60)}")
r = np.corrcoef([isd[s:e].mean() for s, e in blk], [bvis[s:e].mean() for s, e in blk])[0, 1]
print(f"  corr(block D share, block ball visibility) {r:.2f}")
