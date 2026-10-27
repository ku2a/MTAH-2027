"""Closing speed / time-to-contact: does "who is closing in on the ball" beat "who is nearest"?

Idea: look at each player's velocity relative to the ball (as if the ball were static). A far
player the ball is travelling towards is a better bet for the next possession than a near
player the ball is moving away from. Distance alone lags at passes/interceptions and flickers.

Per frame and slot (meters, pitch 105.3 x 68):
  - velocities from positions with a Savitzky-Golay derivative (order 2, 7 frames, as in
    Vidal-Codina 2022); slot swaps give spikes -> player |v| > 12 m/s or ball |v| > 40 m/s = NaN;
    a player with NaN velocity but a position is treated as static (v = 0);
  - closing speed c = (v_player - v_ball) . u, u = unit vector player -> ball (> 0 = gap shrinks);
  - TTC = d / c for c > 0, inf otherwise;
  - earliest interceptor (Spearman-style, a-priori constants): player runs at VMAX after a
    reaction time T_REACT during which he keeps his velocity; the ball keeps its direction and
    decelerates at BALL_DECEL until it stops; interception time = first t on a 0.1 s grid
    (0..6 s, linearly refined) at which the player can be where the ball is.
Pseudo-label: "clear control" of exp-003 (nearest player < 1.5 m for >= 12 frames).
"Loose" frames: in play, ball visible with finite velocity, dmin > 1.5 m.

1) next-controller prediction on the full match (no GT)
2) anticipation at pseudo-label possession changes (lead time) and flicker
3) public GT window, aggregates only (understanding, nothing tuned)
4) "anticipated control" variants in the q8 gap-injection harness (a-priori, no grid search)

Only aggregate numbers are printed. Needs scikit-learn (not a project dependency):
    uv run --with scikit-learn python scripts/explore/closing_speed.py
"""
import warnings

from scipy.signal import savgol_filter
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import *  # noqa: F403

warnings.simplefilter("ignore", RuntimeWarning)

FPS = 25
KICKOFF_2H = 113742
PLAY = [(HALVES[0][0], HALVES[0][1]), (KICKOFF_2H, HALVES[1][1])]
CTRL_DIST, CTRL_FRAMES = 1.5, 12          # exp-003 clear control
HORIZON = 3 * FPS                         # next control must start within 3 s
# a-priori physical constants (not tuned)
SG_WIN, SG_ORD = 7, 2
VMAX_PLAYER, VMAX_BALL = 12.0, 40.0       # m/s, above = tracking artefact
T_REACT, VMAX = 0.7, 7.0                  # s, m/s (Spearman-style)
BALL_DECEL = 2.0                          # m/s^2, rolling ball
T_GRID = np.arange(0, 6.0 + 1e-6, 0.1)
SPEED_BINS = [(0, 5, "slow<5"), (5, 12, "med5-12"), (12, np.inf, "fast>=12")]
TNEXT_BINS = [(0, .5), (.5, 1), (1, 2), (2, 3.01)]
H, A, D, X = 0, 1, 2, 3

tr = atd.load()
N = tr.n_frames
team = tr.equipo.astype(np.int8)
in_play = np.zeros(N, bool)
seg_id = np.full(N, -1)
for i, (a, b) in enumerate(PLAY):
    in_play[a:b] = True
    seg_id[a:b] = i
bv = tr.balon_visible

# ------------------------------------------------------------------ kinematics
P = tr.metros(tr.xy).astype(np.float32)            # (N, S, 2)
B = tr.metros(tr.balon).astype(np.float32)         # (N, 2)


def sg_velocity(x):
    # mode="nearest" keeps NaN propagation local (NaN within the 7-frame window -> NaN)
    return savgol_filter(x, SG_WIN, SG_ORD, deriv=1, delta=1 / FPS, axis=0, mode="nearest").astype(np.float32)


vb = sg_velocity(B)
vb[np.hypot(*vb.T) > VMAX_BALL] = np.nan
vp = sg_velocity(P)
vis_p = np.isfinite(P[..., 0])
bad = vis_p & ~(np.hypot(vp[..., 0], vp[..., 1]) <= VMAX_PLAYER)
print("player velocity unavailable/artefact on %.1f%% of visible slot-frames (treated as static)"
      % (100 * bad.sum() / vis_p.sum()))
vp[~np.isfinite(vp)] = 0
vp[bad] = 0
ball_speed = np.hypot(*vb.T)

rel = B[:, None, :] - P                            # player -> ball
dist = np.hypot(rel[..., 0], rel[..., 1])          # (N, S), NaN if missing
close = ((vp - vb[:, None, :]) * rel).sum(-1) / np.maximum(dist, 1e-3)
ttc = np.where(close > 0, dist / close, np.inf)
ttc[~np.isfinite(dist) | ~np.isfinite(close)] = np.inf
close = np.where(np.isfinite(close), close, -np.inf)
del rel

dist_f = np.where(np.isfinite(dist), dist, np.inf)
dmin = dist_f.min(1)
near = dist_f.argmin(1)
p_near = np.where(np.isfinite(dmin), team[near], -1).astype(np.int8)

loose = in_play & bv & np.isfinite(ball_speed) & (dmin > CTRL_DIST)
print("loose frames (in play, ball visible, finite ball v, dmin>1.5): %d = %.1f%% of play"
      % (loose.sum(), 100 * loose.sum() / in_play.sum()))


def team_min(x, k):
    return np.where(team[None, :] == k, x, np.inf).min(1)


def team_max(x, k):
    return np.where(team[None, :] == k, x, -np.inf).max(1)


ttc_min = ttc.min(1)
p_ttc_raw = np.where(np.isfinite(ttc_min), team[ttc.argmin(1)], -1).astype(np.int8)
p_close_raw = np.where(np.isfinite(close.max(1)), team[close.argmax(1)], -1).astype(np.int8)


# ------------------------------------------------------------------ earliest interceptor
def interception_times(idx, chunk=2000):
    """(len(idx), S) earliest interception time per slot (inf if slot not visible)."""
    out = np.full((len(idx), P.shape[1]), np.inf, np.float32)
    tg = T_GRID.astype(np.float32)
    for c0 in range(0, len(idx), chunk):
        f = idx[c0:c0 + chunk]
        s0 = ball_speed[f]
        e = np.where(s0[:, None] > 0, vb[f] / np.maximum(s0, 1e-6)[:, None], 0)
        tt = np.minimum(tg[None, :], (s0 / BALL_DECEL)[:, None])
        s = s0[:, None] * tt - 0.5 * BALL_DECEL * tt ** 2                      # (n, T)
        bt = B[f][:, None, :] + e[:, None, :] * s[..., None]                   # (n, T, 2)
        q = P[f] + vp[f] * T_REACT                                             # (n, S, 2)
        dd = bt[:, :, None, :] - q[:, None, :, :]
        reach = T_REACT + np.hypot(dd[..., 0], dd[..., 1]) / VMAX              # (n, T, S)
        margin = tg[None, :, None] - reach                                     # >= 0 feasible
        feas = margin >= 0
        has = feas.any(1)
        k = feas.argmax(1)                                                     # (n, S)
        km1 = np.maximum(k - 1, 0)
        m1 = np.take_along_axis(margin, k[:, None, :], 1)[:, 0]
        m0 = np.take_along_axis(margin, km1[:, None, :], 1)[:, 0]
        frac = np.where(m1 > m0, -m0 / np.maximum(m1 - m0, 1e-6), 0)
        t_star = tg[km1] + (tg[k] - tg[km1]) * np.clip(frac, 0, 1)
        t_star = np.where(has, t_star, np.maximum(tg[-1], reach[:, -1, :]))
        t_star[~np.isfinite(P[f][..., 0])] = np.inf
        out[c0:c0 + chunk] = t_star
    return out


li = np.flatnonzero(loose)
icpt = np.full((N, P.shape[1]), np.inf, np.float32)
icpt[li] = interception_times(li)
icpt_min = icpt.min(1)
p_icpt_raw = np.where(np.isfinite(icpt_min), team[icpt.argmin(1)], -1).astype(np.int8)


def hybrid(raw):
    """Nearest player's team when someone is within 1.5 m (or no velocity); `raw` on loose frames."""
    out = np.where(bv, p_near, -1).astype(np.int8)
    m = loose & (raw >= 0)
    out[m] = raw[m]
    return out


# ------------------------------------------------------------------ pseudo-labels
def run_count(x, forward=True):
    s = pd.Series(x if forward else x[::-1])
    c = s.groupby(s.ne(s.shift()).cumsum()).cumcount().values + 1
    return c if forward else c[::-1]


ctl = np.where(bv & (dmin < CTRL_DIST) & (p_near >= 0), p_near, -1)
causal = np.where((ctl >= 0) & (run_count(ctl, True) >= CTRL_FRAMES), ctl, -1)
anti = np.where((ctl >= 0) & (run_count(ctl, False) >= CTRL_FRAMES), ctl, -1)
idx_all = np.arange(N)
next_idx = np.minimum.accumulate(np.where(anti >= 0, idx_all, N)[::-1])[::-1]
last_idx = np.maximum.accumulate(np.where(causal >= 0, idx_all, -1))
miss_cs = np.r_[0, np.cumsum(~bv)]

# target: team of the next clear-control run, starting within 3 s, ball visible in between
j = next_idx
ok = loose & (j < N)
jj = np.minimum(j, N - 1)
ok &= (jj - idx_all <= HORIZON) & (seg_id[jj] == seg_id) & (miss_cs[jj + 1] - miss_cs[idx_all] == 0)
target = np.where(ok, anti[jj], -1)
tnext = (jj - idx_all) / FPS
p_last = np.where(last_idx >= 0, causal[np.maximum(last_idx, 0)], -1)
p_last[(last_idx < 0) | (seg_id[np.maximum(last_idx, 0)] != seg_id)] = -1

# ------------------------------------------------------------------ features + block CV models
tgt_f = np.flatnonzero(target >= 0)
cap = lambda x, m: np.minimum(x, m)  # noqa: E731


def features(f):
    cols = [ball_speed[f]]
    for k in (H, A):
        cols += [cap(team_min(dist_f[f], k), 100), np.log1p(cap(team_min(ttc[f], k), 30)),
                 np.clip(team_max(close[f], k), -20, 40),
                 np.where(team[None, :] == k, np.clip(close[f], 0, None), 0).sum(1),
                 cap(team_min(icpt[f], k), 15)]
    return np.column_stack(cols).astype(np.float32)


Xl = features(li)
Xt = Xl[np.searchsorted(li, tgt_f)]
yt = target[tgt_f]
block = (idx_all // 7500)
fold = block % 5
models = {"(d1) logistic": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=500)),
          "(d2) GBM": lambda: HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05,
                                                             max_leaf_nodes=15, random_state=0)}
p_model_raw = {}
for name, mk in models.items():
    raw = np.full(N, -1, np.int8)
    for k in range(5):
        m = mk().fit(Xt[fold[tgt_f] != k], yt[fold[tgt_f] != k])
        te = li[fold[li] == k]
        raw[te] = m.predict(Xl[fold[li] == k])
    p_model_raw[name] = raw

preds = {"(a) nearest now": p_near, "(b) min TTC": hybrid(p_ttc_raw),
         "(b2) max closing speed": hybrid(p_close_raw), "(c) earliest interceptor": hybrid(p_icpt_raw)}
preds.update({k: hybrid(v) for k, v in p_model_raw.items()})
ref_last = {"(ref) last clear control": p_last}

# ------------------------------------------------------------------ 1) next-controller prediction
print("\n=== 1) next clear-control team from loose frames (full match, pseudo-labels, block CV) ===")
episodes = len(np.unique(jj[tgt_f]))
print("target frames %d (%.0f%% of loose frames), distinct target control runs %d; P(target=H) %.2f"
      % (len(tgt_f), 100 * len(tgt_f) / loose.sum(), episodes, (yt == H).mean()))
cols = [(lab, (ball_speed[tgt_f] >= lo) & (ball_speed[tgt_f] < hi)) for lo, hi, lab in SPEED_BINS]
cols += [("t %.1f-%.1fs" % (lo, min(hi, 3)), (tnext[tgt_f] >= lo) & (tnext[tgt_f] < hi)) for lo, hi in TNEXT_BINS]
print("  %-26s %6s | " % ("predictor", "all") + " ".join("%9s" % c for c, _ in cols))
print("  %-26s %6d | " % ("n frames", len(tgt_f)) + " ".join("%9d" % m.sum() for _, m in cols))
for name, p in {**preds, **ref_last}.items():
    hit = p[tgt_f] == yt
    print("  %-26s %6.3f | " % (name, hit.mean()) + " ".join("%9.3f" % hit[m].mean() for _, m in cols))
# who wins where: nearest vs interceptor disagreement
dis = preds["(a) nearest now"][tgt_f] != preds["(c) earliest interceptor"][tgt_f]
print("  nearest vs interceptor disagree on %.1f%% of target frames; there: nearest right %.2f, "
      "interceptor right %.2f" % (100 * dis.mean(), (preds["(a) nearest now"][tgt_f] == yt)[dis].mean(),
                                  (preds["(c) earliest interceptor"][tgt_f] == yt)[dis].mean()))
# per-episode view (one vote per control run: the first loose frame of its 3 s horizon)
first = np.r_[True, jj[tgt_f][1:] != jj[tgt_f][:-1]]
print("  first loose frame of each episode (n=%d): " % first.sum()
      + ", ".join("%s %.3f" % (n.split()[0], (p[tgt_f][first] == yt[first]).mean()) for n, p in preds.items()))

# ------------------------------------------------------------------ 2) anticipation + flicker
print("\n=== 2) anticipation at pseudo-label control changes and flicker (full match) ===")
st = np.flatnonzero((ctl >= 0) & (np.r_[-2, ctl[:-1]] != ctl))
en = np.flatnonzero((ctl >= 0) & (np.r_[ctl[1:], -2] != ctl)) + 1
keep = (en - st >= CTRL_FRAMES) & in_play[st]
st, en = st[keep], en[keep]
tm = ctl[st]
rows = []
for i in range(1, len(st)):
    a, b = en[i - 1], st[i]
    if seg_id[a - 1] != seg_id[b] or b - a > HORIZON or b - a < 1 or miss_cs[b] - miss_cs[a] > 0:
        continue
    rows.append((a, b, tm[i - 1], tm[i]))
tr_df = pd.DataFrame(rows, columns=["a", "b", "old", "new"])
chg = tr_df[tr_df.old != tr_df.new]
same = tr_df[tr_df.old == tr_df.new]
print("consecutive clear-control runs <=3 s apart with ball visible between: %d (team change %d, same %d);"
      " loose interval length p50 %.2f s (changes) / %.2f s (same)" % (
          len(tr_df), len(chg), len(same), np.median(chg.b - chg.a) / FPS, np.median(same.b - same.a) / FPS))


def lead(p, a, b, new):
    wrong = np.flatnonzero(p[a:b] != new)
    return (b - a) if not len(wrong) else (b - a - 1 - wrong[-1])


print("  %-26s %9s %9s %8s %8s %10s %12s | %10s" % (
    "predictor", "lead p50s", "lead mean", "lead>0", "full", "lead/int", "hit>=12fr", "false>=12fr"))
for name, p in preds.items():
    L = np.array([lead(p, r.a, r.b, r.new) for r in chg.itertuples()])
    frac = L / (chg.b - chg.a).values
    long_int = (chg.b - chg.a).values >= CTRL_FRAMES
    hit = (L >= CTRL_FRAMES)[long_int].mean()
    Ls = np.array([lead(p, r.a, r.b, 1 - r.new) for r in same.itertuples()])
    fa = (Ls >= CTRL_FRAMES)[(same.b - same.a).values >= CTRL_FRAMES].mean()
    print("  %-26s %9.2f %9.2f %8.2f %8.2f %10.2f %12.2f | %10.2f" % (
        name, np.median(L) / FPS, L.mean() / FPS, (L > 0).mean(), (L == (chg.b - chg.a).values).mean(),
        np.median(frac), hit, fa))
print("  (lead = frames before the new run during which the predictor points to the new team without"
      " interruption; hit/false = share of intervals >=12 frames where the last >=12 frames point to the"
      " new team / to the other team when there was no change)")
lmin = loose.sum() / FPS / 60
pair = loose[1:] & loose[:-1]
print("  flicker: switches per minute of loose-ball time (%.1f min):" % lmin)
for name, p in preds.items():
    sw = (p[1:] != p[:-1]) & pair
    print("    %-26s %6.1f /min" % (name, sw.sum() / lmin))
# all visible play frames (hybrid predictors switch to nearest under 1.5 m)
vmin_ = (bv & in_play).sum() / FPS / 60
pair_v = (bv & in_play)[1:] & (bv & in_play)[:-1]
print("  flicker on all ball-visible play (%.1f min): " % vmin_ + ", ".join(
    "%s %.1f" % (n.split()[0], ((p[1:] != p[:-1]) & pair_v).sum() / vmin_) for n, p in preds.items()))

# ------------------------------------------------------------------ 3) public GT window
print("\n=== 3) public GT window (understanding only, aggregates) ===")
gt = gt_codes()
w = np.arange(LO, HI)
alive = w[(gt[w] <= A)]
tseq = gt[alive]
chg_f = alive[1:][tseq[1:] != tseq[:-1]]
new_t = gt[chg_f]
print("GT H<->A changes (ignoring D in between): %d" % len(chg_f))
def debounce(p, lo=LO, hi=HI):
    """Held team over [lo, hi): runs of p >= 0 lasting >= 12 frames, backdated to the run start."""
    q = p[lo:hi]
    s0 = np.flatnonzero((q >= 0) & (np.r_[-2, q[:-1]] != q))
    e0 = np.flatnonzero((q >= 0) & (np.r_[q[1:], -2] != q)) + 1
    marks = np.full(hi - lo, -1, np.int8)
    for s, e in zip(s0, e0):
        if e - s >= CTRL_FRAMES:
            marks[s:e] = q[s]
    held = pd.Series(np.where(marks >= 0, marks, np.nan)).ffill().values
    return held


alive_min = (gt[w] <= A).sum() / FPS / 60
held_preds = {k: debounce(v) for k, v in preds.items()}
held_preds["(ref) exp-003 switch"] = pd.Series(np.where(causal[w] >= 0, causal[w], np.nan)).ffill().values
print("GT team changes per alive minute: %.2f" % (len(chg_f) / alive_min))
print("  %-26s %5s %7s %7s %7s %9s %12s" % ("predictor", "found", "p25 s", "p50 s", "p75 s", "|lag| p50",
                                          "switch/min"))
for name, hp in held_preds.items():
    sw = np.flatnonzero(np.isfinite(hp[1:]) & np.isfinite(hp[:-1]) & (hp[1:] != hp[:-1])) + 1 + LO
    lags = []
    for g, nt in zip(chg_f, new_t):
        c = sw[(np.abs(sw - g) <= HORIZON) & (hp[np.clip(sw - LO, 0, None)] == nt)]
        if len(c):
            lags.append(c[np.argmin(np.abs(c - g))] - g)
    lags = np.array(lags) / FPS
    print("  %-26s %2d/%2d %7.2f %7.2f %7.2f %9.2f %12.2f" % (
        name, len(lags), len(chg_f), *np.percentile(lags, [25, 50, 75]), np.median(np.abs(lags)),
        len(sw) / alive_min))
print("  (predictor debounced: switch only on >=12-frame runs, backdated to the run start; lag ="
      " that switch closest to the GT change within +-3 s minus the GT change; negative = earlier)")
m_alive = (gt[w] <= A) & bv[w]
m_loose = m_alive & (dmin[w] > CTRL_DIST)
print("  team accuracy vs GT, alive frames with ball visible (n=%d) / and dmin>1.5 m (n=%d):"
      % (m_alive.sum(), m_loose.sum()))
for name, p in {**preds, **ref_last}.items():
    print("    %-26s %.3f / %.3f" % (name, (p[w][m_alive] == gt[w][m_alive]).mean(),
                                     (p[w][m_loose] == gt[w][m_loose]).mean()))

# where does the GT put the switch during a loose ball that changes team (pseudo last != next)?
m_x = m_loose & (target[w] >= 0) & (p_last[w] >= 0) & (target[w] != p_last[w])
print("  loose alive frames whose last and next clear control differ (n=%d): GT == last team %.2f,"
      " == next team %.2f" % (m_x.sum(), (gt[w][m_x] == p_last[w][m_x]).mean(),
                              (gt[w][m_x] == target[w][m_x]).mean()))

# ------------------------------------------------------------------ 4) q8 harness
print("\n=== 4) anticipated-control variants in the q8 gap-injection harness ===")
BLOCK = HI - LO
sl = slice(LO, HI)
gw = gt[sl]
with np.errstate(all="ignore"):
    mean_spd = np.nanmean(tr.velocidad, 1)
slow = pd.Series(mean_spd).rolling(75, center=True, min_periods=1).mean().values < 1.0


def hold(conf):
    out = np.full(len(conf), X, np.int8)
    cur = X
    for i, c in enumerate(conf):
        if c >= 0:
            cur = c
        out[i] = cur
    return out


def control_runs(conf):
    """[(start, stop, team)] runs of constant conf >= 0 of length >= CTRL_FRAMES."""
    s0 = np.flatnonzero((conf >= 0) & (np.r_[-2, conf[:-1]] != conf))
    e0 = np.flatnonzero((conf >= 0) & (np.r_[conf[1:], -2] != conf)) + 1
    k = e0 - s0 >= CTRL_FRAMES
    return list(zip(s0[k], e0[k], conf[s0[k]]))


def variant(vis, mode, p=None):
    """mode: 'base' exp-003 (switch after 12 frames), 'backdate' (switch at the run start),
    'anticip' (backdate + extend over the preceding stretch where p points to the run's team
    for >= 12 frames with the ball visible)."""
    conf = np.where((dmin[sl] < CTRL_DIST) & (p_near[sl] >= 0) & vis, p_near[sl], -1)
    pw = np.where(vis, p[sl], -1) if p is not None else None
    marks = np.full(BLOCK, -1, np.int8)
    for s, e, t in control_runs(conf):
        if mode == "base":
            marks[s + CTRL_FRAMES - 1:e] = t
            continue
        marks[s:e] = t
        if mode == "anticip":
            b = s
            while b > 0 and pw[b - 1] == t and conf[b - 1] < 0:
                b -= 1
            if s - b >= CTRL_FRAMES:
                marks[b:s] = t
    team_w = hold(marks)
    pred = team_w.copy()
    pred[slow[sl] & (pred != X)] = D
    out = np.full(N, X, np.int8)
    out[sl] = pred
    return out


donors = [s for s in range(LO + BLOCK, HALVES[0][1] - BLOCK + 1, BLOCK)]
donors += [s for s in range(KICKOFF_2H, HALVES[1][1] - BLOCK + 1, BLOCK)]
masks = [bv[sl]] + [bv[sl] & bv[s:s + BLOCK] for s in donors]
vars_ = {"(a) exp-003 heuristic": ("base", None),
         "(v1) backdate to run start": ("backdate", None),
         "(v2) v1 + interceptor stretch": ("anticip", preds["(c) earliest interceptor"]),
         "(v3) v1 + min-TTC stretch": ("anticip", preds["(b) min TTC"])}
res = {k: np.array([[pm.evaluate(gt, variant(m, *v))[c] for c in ("spell_f1_mean", "macro_f1", "n_pred_spells")]
                    for m in masks]) for k, v in vars_.items()}
ref = res["(a) exp-003 heuristic"][1:, 0]
print("  %-32s %9s | %15s %6s %9s | %13s | %7s" % ("variant", "noinj sF1", "donors sF1", "dmean", "W/L/T",
                                                  "macroF1", "#spells"))
for k, r in res.items():
    sp = r[1:, 0]
    dlt = sp - ref
    print("  %-32s %9.3f | %8.3f±%.3f %+6.3f %3d/%2d/%2d | %6.3f±%.3f | %7.1f" % (
        k, r[0, 0], sp.mean(), sp.std(), dlt.mean(), (dlt > 1e-9).sum(), (dlt < -1e-9).sum(),
        (np.abs(dlt) <= 1e-9).sum(), r[1:, 1].mean(), r[1:, 1].std(), r[1:, 2].mean()))
