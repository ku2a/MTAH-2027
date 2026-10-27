"""Split the closing speed of exp-010 into its two components (family `ball_kin2`).

closing speed c = (v_player - v_ball) . u  (u = unit vector player -> ball) mixes two things:
  ball_to = -v_ball . u   the ball travels towards the player (a pass aimed at him: likely receiver)
  run_to  =  v_player . u the player runs towards the ball (pressing / interception attempt)
Plus the geometry of the ball's path: perpendicular distance of each player to the ball's ray
(players ahead of the ball only) and the team of the best-aligned player when the ball is moving.
Per team: max ball_to (players < 40 m), max / sum of positive run_to (players < 20 m), min distance
to the ray (ahead, < 40 m), and H-A differences. Ball-visible graded frames only (NaN elsewhere).
Constants a priori (Savitzky-Golay 7 frames as exp-010, artefact caps 12 / 40 m/s).
    uv run python scripts/explore/ball_kin2.py
"""
from featlib import *  # noqa: F403

VMAX_PLAYER, VMAX_BALL = 12.0, 40.0
R_BALL_TO, R_RUN, R_RAY = 40.0, 20.0, 40.0
MOVING = 5.0  # m/s: the ball is "travelling"

tr = load_tracking()
lab = labels(tr)
N = tr.n_frames
P = oriented_xy(tr)
B = oriented_ball(tr)
graded = np.zeros(N, bool)
for a, b in HALVES:
    graded[a:b] = True
idx = np.flatnonzero(graded & np.isfinite(B[:, 0]))

vb = velocities(B)
vb[~(np.hypot(vb[:, 0], vb[:, 1]) <= VMAX_BALL)] = np.nan
vp = velocities(P)
vp[~(np.hypot(vp[..., 0], vp[..., 1]) <= VMAX_PLAYER)] = 0

Pi, Bi, vpi = P[idx], B[idx], vp[idx]
vbi = np.where(np.isfinite(vb[idx]), vb[idx], 0)
rel = Bi[:, None, :] - Pi                          # player -> ball
d = np.hypot(rel[..., 0], rel[..., 1])
u = rel / np.maximum(d, 1e-3)[..., None]
ball_to = -(vbi[:, None, :] * u).sum(-1)           # > 0: ball moving towards the player
run_to = (vpi * u).sum(-1)                         # > 0: player moving towards the ball
bs = np.hypot(vbi[:, 0], vbi[:, 1])
e = vbi / np.maximum(bs, 1e-6)[:, None]            # ball direction
along = -(rel * e[:, None, :]).sum(-1)             # projection of (player - ball) on the ball direction
perp = np.abs(-rel[..., 0] * e[:, None, 1] + rel[..., 1] * e[:, None, 0])
ahead = (along > 0) & (along < R_RAY) & (bs[:, None] > MOVING)
team_slot = tr.equipo

cols, names = [], []


def agg(v, mask, fn, fill):
    return fn(np.where(mask & np.isfinite(v), v, fill), 1)


vis = np.isfinite(d)
for k, t in ((H, "H"), (A, "A")):
    m = vis & (team_slot == k)[None, :]
    bt = agg(ball_to, m & (d < R_BALL_TO), np.max, -np.inf)
    rt_max = agg(run_to, m & (d < R_RUN), np.max, -np.inf)
    rt_sum = agg(np.clip(run_to, 0, None), m & (d < R_RUN), np.sum, 0)
    ray = agg(perp, m & ahead, np.min, np.inf)
    cols += [bt, rt_max, rt_sum, ray]
    names += [f"ball_to_max_{t}", f"run_to_max_{t}", f"run_to_sum_{t}", f"ray_perp_min_{t}"]
C = {n: np.where(np.isfinite(c), c, np.nan).astype(np.float32) for n, c in zip(names, cols)}
for base in ("ball_to_max", "run_to_max", "run_to_sum", "ray_perp_min"):
    C[f"{base}_diff"] = C[f"{base}_H"] - C[f"{base}_A"]
# best-aligned receiver: smallest perpendicular distance among players ahead of a travelling ball
pr = np.where(ahead & vis, perp, np.inf)
j = np.argmin(pr, 1)
ok = np.isfinite(pr[np.arange(len(j)), j])
C["ray_target_team"] = np.where(ok, np.where(team_slot[j] == A, 1.0, -1.0), 0.0).astype(np.float32)
# the closing speed of exp-010 (sum of both components) for comparison
close = ball_to + run_to
for k, t in ((H, "H"), (A, "A")):
    m = vis & (team_slot == k)[None, :] & (d < R_BALL_TO)
    C[f"closing_max_{t}"] = agg(close, m, np.max, -np.inf).astype(np.float32)
C["closing_max_diff"] = C["closing_max_H"] - C["closing_max_A"]
C["ball_speed"] = bs.astype(np.float32)

names = list(C)
Xk = np.full((N, len(names)), np.nan, np.float32)
Xk[idx] = np.column_stack([np.where(np.isfinite(C[n]), C[n], np.nan) for n in names])
save_family("ball_kin2", Xk, names)
print("=== ball_kin2: screening on all ball-visible train frames ===")
screen(Xk, names, lab)

# the components matter most when the ball is loose and travelling: screen that subset too
loose_fast = lab["train"] & (lab["dmin"] > CTRL_DIST) & (np.nan_to_num(Xk[:, names.index("ball_speed")]) > 12)
print(f"\n=== loose & fast ball (dmin > 1.5 m, ball > 12 m/s): {loose_fast.sum()} train frames ===")
lab_lf = dict(lab, train=loose_fast, confident=lab["confident"] & loose_fast)
screen(Xk, names, lab_lf, top=12)
print("\nGBM on loose & fast frames: closing speed (sum) only vs split components")
sel_sum = [names.index(n) for n in ("closing_max_H", "closing_max_A", "closing_max_diff", "ball_speed")]
sel_split = [i for i, n in enumerate(names) if not n.startswith("closing")]
gbm_cv(Xk[:, sel_sum], lab_lf)
gbm_cv(Xk[:, sel_split], lab_lf)
gbm_cv(Xk, lab_lf)
