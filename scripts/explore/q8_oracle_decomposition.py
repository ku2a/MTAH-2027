"""Q8: how many spellF1 points are at stake in each sub-problem, under realistic ball visibility?

The public window has the ball visible ~88% of the time, the full match only ~59%, in long gaps.
To get realistic numbers we transplant the real ball-visibility pattern of other 7500-frame blocks
of the graded match onto the public window (visible = real_visible AND donor_visible), then score
the exp-003 heuristic and several oracle variants (GT copied into one sub-problem at a time).

Nothing is tuned here: the heuristic parameters are the exp-003 ones, and the GT is only used to
build oracles. Only aggregate numbers are printed.

Run from the repo root:  uv run python scripts/explore/q8_oracle_decomposition.py
"""
from common import *

H, A, D, X = 0, 1, 2, 3
FPS = 25
BLOCK = HI - LO  # 7500 frames, same length as the public window
KICKOFF_2ND = 113742  # 2nd-half frames before this are all D (pre-kickoff)

# exp-003 heuristic parameters (not tuned here)
CTRL_DIST = 1.5  # m
CTRL_FRAMES = 12  # consecutive frames of clear control
D_SPEED = 1.0  # m/s, 3 s rolling mean of the mean player speed
D_WINDOW = 75  # frames

tr = atd.load()
gt = gt_codes()
N = tr.n_frames
w = slice(LO, HI)
gw = gt[w]

near = tr.mas_cercano_al_balon()
near_team = np.where(near >= 0, tr.equipo[np.clip(near, 0, None)], -1)
dist = tr.distancia_al_balon()
dmin = np.nanmin(np.where(np.isfinite(dist), dist, np.inf), 1)
ball_vis = tr.balon_visible
with np.errstate(all="ignore"):
    mean_spd = np.nanmean(tr.velocidad, 1)  # same as features.py
slow = pd.Series(mean_spd).rolling(D_WINDOW, center=True, min_periods=1).mean().values < D_SPEED


# -- heuristic --------------------------------------------------------------------------------

def stable_control(team, k):
    """Team id on frames where `team` has been constant (and >= 0) for >= k frames, else -1."""
    out = np.full(len(team), -1, np.int8)
    s = pd.Series(team)
    for t in (H, A):
        run = s.eq(t).astype(int).groupby(s.ne(t).cumsum()).cumsum().values
        out[run >= k] = t
    return out


def hold(conf):
    """Forward-hold the last confident team; X before the first one."""
    out = np.full(len(conf), X, np.int8)
    cur = X
    for i, c in enumerate(conf):
        if c >= 0:
            cur = c
        out[i] = cur
    return out


def heuristic(visible):
    """exp-003 heuristic on the public window given a ball-visibility mask (window-length).

    Returns (team_hold, pred) as window-length arrays: team_hold has no D, pred adds the speed D.
    """
    close = (dmin[w] < CTRL_DIST) & (near_team[w] >= 0) & visible
    conf = np.where(close, near_team[w], -1)
    team = hold(stable_control(conf, CTRL_FRAMES))
    pred = team.copy()
    pred[slow[w] & (pred != X)] = D
    return team, pred


def full(pred_w):
    out = np.full(N, X, np.int8)
    out[w] = pred_w
    return out


def gaps(missing):
    """[(start, stop)] runs of True in a boolean array."""
    e = np.diff(np.concatenate(([0], missing.astype(np.int8), [0])))
    return list(zip(np.flatnonzero(e == 1), np.flatnonzero(e == -1)))


# -- donor masks ------------------------------------------------------------------------------

donors = [(s, "1st") for s in range(LO + BLOCK, HALVES[0][1] - BLOCK + 1, BLOCK)]
donors += [(s, "2nd") for s in range(KICKOFF_2ND, HALVES[1][1] - BLOCK + 1, BLOCK)]
real_vis_w = ball_vis[w]

masks = [("no injected gaps", real_vis_w.copy(), real_vis_w.mean())]
for s, half in donors:
    pat = ball_vis[s:s + BLOCK]
    masks.append((f"donor {half}", real_vis_w & pat, pat.mean()))

print(f"public window: ball visible {real_vis_w.mean():.3f}; {len(donors)} donor blocks "
      f"({sum(h == '1st' for _, h in donors)} 1st half, {sum(h == '2nd' for _, h in donors)} 2nd half)")
dv = np.array([m.mean() for _, m, _ in masks[1:]])
print(f"combined window visibility over donors: mean {dv.mean():.3f}  min {dv.min():.3f}  max {dv.max():.3f}")
glen = np.concatenate([[b - a for a, b in gaps(~m)] for _, m, _ in masks[1:]]) / FPS
print(f"gaps in transplanted masks: n/donor {len(glen) / len(donors):.1f}, median {np.median(glen):.1f} s, "
      f"frac>5s {np.mean(glen > 5):.2f}")
print(f"GT D share on ball-missing frames (pooled over donors): "
      f"{np.mean(np.concatenate([gw[~m] == D for _, m, _ in masks[1:]])):.3f}  "
      f"(on visible frames {np.mean(np.concatenate([gw[m] == D for _, m, _ in masks[1:]])):.3f})\n")


# -- variants ---------------------------------------------------------------------------------

def variants(vis):
    miss = ~vis
    team, a = heuristic(vis)
    out = {}
    out["(a) heuristic"] = a
    b = np.where(gw == D, D, team).astype(np.int8)  # alive/dead from GT, team from heuristic hold
    out["(b) a + oracle D"] = b
    out["(h) a + oracle team (heur. D)"] = np.where((a != D) & (gw != D), gw, a).astype(np.int8)
    out["(c) a + oracle in gaps"] = np.where(miss, gw, a).astype(np.int8)
    out["(d) a + oracle where ball visible"] = np.where(vis, gw, a).astype(np.int8)
    out["(e1) b + oracle in gaps"] = np.where(miss, gw, b).astype(np.int8)
    out["(g) b + oracle where ball visible"] = np.where(vis, gw, b).astype(np.int8)
    out["(e2)=(f) a with X in gaps (hold)"] = np.where(miss, X, a).astype(np.int8)
    out["(e3) b with X in gaps"] = np.where(miss, X, b).astype(np.int8)
    for L in (5, 10, 30):
        p = gw.copy()
        for s, e in gaps(miss):
            if e - s > L * FPS:
                p[s:e] = X
        out[f"ceiling: GT, gaps>{L}s -> X"] = p
    # Same ceiling but D inside the gaps is known: only the team inside gaps is unknown (held).
    p = gw.copy()
    for s, e in gaps(miss):
        if e - s > 5 * FPS:
            alive_before = np.flatnonzero(gw[:s] < D)
            held = gw[alive_before[-1]] if len(alive_before) else X
            p[s:e] = np.where(gw[s:e] == D, D, held)
    out["ceiling: GT, gaps>5s team held, D kept"] = p
    return out


rows = {}  # variant -> list of (spell, macro, n_spells, donor visibility)
for name, vis, donor_vis in masks:
    for k, p in variants(vis).items():
        r = pm.evaluate(gt, full(p))
        rows.setdefault(k, []).append((r["spell_f1_mean"], r["macro_f1"], r["n_pred_spells"], donor_vis))

n_gt = pm.evaluate(gt, gt)["n_gt_spells"]
print(f"GT spells in window: {n_gt}  (one spell ~ {100 / n_gt:.0f}% of recall; ~6 spellF1 pts)\n")

bins = [("vis>=.75", lambda v: v >= 0.75), ("vis.50-.75", lambda v: (v >= 0.5) & (v < 0.75)),
        ("vis<.50", lambda v: v < 0.5)]
vis_all = np.array([dvis for _, _, dvis in masks[1:]])
print("bins (donor block's own ball visibility; spellF1 mean per bin): " +
      ", ".join(f"{b} n={int(f(vis_all).sum())}" for b, f in bins) + "\n")

a_ref = np.array(rows["(a) heuristic"])[1:]
hdr = (f"{'variant':<34} {'noinj sF1':>9} | {'donors sF1 mean±std':>19} {'min':>5} {'max':>5} "
       f"{'Δ vs a':>6} | {'mF1 mean±std':>12} | {'#spells':>7} | "
       + " ".join(f"{b:>10}" for b, _ in bins))
print(hdr)
print("-" * len(hdr))
for k, lst in rows.items():
    arr = np.array(lst)
    ref, don = arr[0], arr[1:]
    sp, mf, ns, vv = don.T
    per_bin = []
    for _, f in bins:
        m = f(vv)
        per_bin.append(f"{sp[m].mean():>10.3f}" if m.any() else f"{'-':>10}")
    print(f"{k:<34} {ref[0]:>9.3f} | {sp.mean():>12.3f}±{sp.std():.3f} {sp.min():>5.3f} {sp.max():>5.3f} "
          f"{(sp - a_ref[:, 0]).mean():>+6.3f} | {mf.mean():>6.3f}±{mf.std():.3f} | {ns.mean():>7.1f} | "
          + " ".join(per_bin))
