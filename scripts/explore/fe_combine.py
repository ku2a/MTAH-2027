"""exp-012: combine the team-descriptor families (FE*, FB*) and decode them with a 2-state HMM.

1) Family value: blocked-CV GBM on the full-match pseudo-label for all ball-free families, each
   family left out in turn, static vs temporal groups, ball families, and everything.
2) Out-of-fold P(A) on every play frame: P_free (ball-free features, usable inside gaps) and
   P_both (all features, ball-visible frames). P_all from fb_ball.py (FB6) is reused.
3) Decoder: 2-state Viterbi over the team (H/A) per half. Emission = tempered log of
   P(A|x)/prior; switch probability per frame = 1 / mean possession length, from the literature
   rate of ~3 possessions per minute (notes V2). The temperature is picked WITHOUT GT: the one whose
   full-match switch rate is closest to 3/min. D = exp-003 speed rule (+ Q10 in one variant).
4) Evaluation: gap-injection harness on the public window (19 donors, as exp-007/009/011) and a
   full-match self-consistency test (ball hidden with another block's pattern; no GT).

Optimised to run alone: one process, GBMs fitted on every 5th frame (consecutive frames are
near-duplicates), all cores. Only aggregate numbers are printed.
    uv run python scripts/explore/fe_combine.py
"""
import sys
import time

from featlib import *  # noqa: F403
sys.path.insert(0, os.path.join(ROOT, "scripts", "explore"))
from gaplib import Features, find_gaps, predict, q10_dead  # noqa: E402
from whistle_detect import detect  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

D, X = 2, 3
STEP = 5            # fit on every 5th training frame
CLIP = 0.02         # probability clipping before the log
POSS_PER_MIN = 3.0  # literature rate (notes, idea V2): prior for the switch probability
TEMPS = [1 / 25, 1 / 12, 1 / 5, 1.0]
FREE = ["goalside", "shape", "convergence", "graph_intra", "space", "leadlag", "sync", "tda", "multiscale"]
STATIC = FREE[:5]
TEMPORAL = FREE[5:]
BALL = ["ball_pressure", "ball_structure", "ball_space", "ball_graph", "ball_motion"]
T0 = time.time()


def tick(msg):
    print(f"[{time.time() - T0:6.1f}s] {msg}", flush=True)


tr = load_tracking()
lab = labels(tr)
N = tr.n_frames
play = lab["play"]
gt = lab["gt"]
win = np.zeros(N, bool)
win[LO:HI] = True
alive_w = win & (gt < 2)

# fold of every 5-minute block, same recipe as featlib.gbm_cv
nb = N // BLOCK + 1
fold_of_block = np.random.default_rng(0).permutation(nb) % 5
fold = fold_of_block[lab["blocks"]]


def oof(Xm, fit_mask):
    """Out-of-fold P(A) on every play frame; fitted on every STEP-th frame of fit_mask."""
    p = np.full(N, np.nan, np.float32)
    y = lab["team"]
    sub = np.zeros(N, bool)
    sub[::STEP] = True
    for k in range(5):
        trn = np.flatnonzero(fit_mask & sub & (fold != k))
        te = np.flatnonzero(play & (fold == k))
        clf = HistGradientBoostingClassifier(max_iter=200, random_state=0)
        clf.fit(Xm[trn], y[trn])
        p[te] = clf.predict_proba(Xm[te])[:, 1]
    return p


def scores(p, name):
    m = lab["train"]
    y = lab["team"][m] == A
    acc = np.mean((p[m] > 0.5) == y)
    auc = roc_auc_score(y, p[m])
    gv = alive_w & lab["ball"]
    gm = alive_w & ~lab["ball"]
    g_acc_v = np.mean((p[gv] > 0.5) == (gt[gv] == A))
    g_acc_m = np.mean((p[gm] > 0.5) == (gt[gm] == A))
    print(f"  {name:<34} pseudo acc {acc:.3f} AUC {auc:.3f} | read-only GT acc: ball vis {g_acc_v:.3f}"
          f"  ball missing {g_acc_m:.3f} (n={gm.sum()})", flush=True)
    return acc, auc


# ============================================================ 1) family value (blocked CV)
fams = {}
for f in FREE + BALL:
    Xf, nf = load_families([f])
    fams[f] = Xf
    print(f"family {f:<15} {Xf.shape[1]:>4} features")
tick("families loaded")


def stack(names):
    return np.concatenate([fams[f] for f in names], 1)


print("\n=== 1) blocked-CV GBM on the full-match pseudo-label (fit on every 5th frame) ===")
X_free = stack(FREE)
P_free = oof(X_free, lab["train"])
base_acc, base_auc = scores(P_free, f"ALL ball-free ({X_free.shape[1]})")
rows = []
for f in FREE:
    Xm = stack([g for g in FREE if g != f])
    acc, auc = scores(oof(Xm, lab["train"]), f"  without {f}")
    rows.append((f, base_acc - acc, base_auc - auc))
scores(oof(stack(STATIC), lab["train"]), "static geometry only")
scores(oof(stack(TEMPORAL), lab["train"]), "temporal/topology only")
X_ball = stack(BALL)
scores(oof(X_ball, lab["train"]), f"ball families ({X_ball.shape[1]})")
X_both = np.concatenate([X_free, X_ball], 1)
P_both = oof(X_both, lab["train"])
scores(P_both, f"everything ({X_both.shape[1]})")
print("\nleave-one-family-out drop (bigger = family adds unique information):")
print(pd.DataFrame(rows, columns=["family", "acc_drop", "auc_drop"]).sort_values("auc_drop", ascending=False)
      .round(4).to_string(index=False))
del fams, X_free, X_ball, X_both
tick("family value done")

# reliability of P_free (is it calibrated enough to be an HMM emission?)
m = lab["train"]
bins = np.linspace(0, 1, 6)
cb = np.digitize(P_free[m], bins[1:-1])
print("\nP_free calibration on train frames (bin: mean P -> observed A rate, n):")
for b in range(5):
    sel = cb == b
    print(f"  [{bins[b]:.1f},{bins[b + 1]:.1f}) {P_free[m][sel].mean():.3f} -> {np.mean(lab['team'][m][sel] == A):.3f}  n={sel.sum()}")

P_all = np.load(os.path.join(OUT, "fb6_oof.npz"))["P_all"]
np.savez_compressed(os.path.join(OUT, "fe_combine_oof.npz"), P_free=P_free, P_both=P_both)

# ============================================================ 2) decoder
prior = np.mean(lab["team"][lab["train"]] == A)
ev = detect(25)
ev = ev[(ev.max_contrast >= 35) & (ev.max_harm >= 20) & (ev.dur_s >= 0.4)]  # "strong" (exp-006)
F = Features(tr, ev.frame.values)
p_sw = POSS_PER_MIN / 60 / FPS  # one possession change per ~20 s of play


def viterbi(p, temp):
    """Most likely H/A sequence for P(A) per frame (NaN = uninformative)."""
    p = np.clip(np.where(np.isfinite(p), p, prior), CLIP, 1 - CLIP)
    la = temp * np.log(p / prior)
    lh = temp * np.log((1 - p) / (1 - prior))
    ls, lc = np.log(p_sw), np.log(1 - p_sw)
    n = len(p)
    back = np.zeros((n, 2), bool)  # True = came from the other state
    vh, va = lh[0], la[0]
    for i in range(1, n):
        sh, oh = vh + lc, va + ls
        sa, oa = va + lc, vh + ls
        back[i, 0] = oh > sh
        back[i, 1] = oa > sa
        vh = max(sh, oh) + lh[i]
        va = max(sa, oa) + la[i]
    out = np.zeros(n, np.int8)
    s = int(va > vh)
    for i in range(n - 1, -1, -1):
        out[i] = s
        if back[i, s]:
            s = 1 - s
    return out


def emission(vis, p_vis, p_miss):
    """P(A) per frame: p_vis where the ball is visible, p_miss elsewhere (None = uninformative)."""
    pm_ = np.full(N, np.nan, np.float32) if p_miss is None else p_miss
    return np.where(vis, p_vis, pm_)


def decode(vis, p_vis, p_miss, temp, segs, q10=False):
    e = emission(vis, p_vis, p_miss)
    out = np.full(N, X, np.int8)
    for lo, hi in segs:
        team = viterbi(e[lo:hi], temp)
        pred = team.copy()
        dead = F.slow[lo:hi].copy()
        if q10:
            for s, t in find_gaps(~vis[lo:hi]):
                dq = q10_dead(F, vis, s + lo, t + lo, lo, hi)
                if dq is not None:
                    dead[dq[0] - lo:dq[1] - lo] = True
        pred[dead] = D
        out[lo:hi] = pred
    return out


def hysteresis(vis, p_vis, segs):
    """FB6 reference: 1 s centred median of P(A), hysteresis 0.35/0.65, hold through gaps."""
    out = np.full(N, X, np.int8)
    for lo, hi in segs:
        pv = pd.Series(np.where(vis[lo:hi], p_vis[lo:hi], np.nan)).rolling(FPS, center=True, min_periods=1).median().values
        cur, team = X, np.full(hi - lo, X, np.int8)
        for i, v in enumerate(pv):
            if v > 0.65:
                cur = A
            elif v < 0.35:
                cur = H
            team[i] = cur
        team[F.slow[lo:hi] & (team != X)] = D
        out[lo:hi] = team
    return out


def switches_per_min(pred, segs):
    n, frames = 0, 0
    for lo, hi in segs:
        t = pred[lo:hi]
        t = t[t < 2]
        n += np.sum(t[1:] != t[:-1])
        frames += hi - lo
    return n / (frames / FPS / 60)


def spell_rate(pred, segs):
    f = pm.fill_abstentions(pred, segs)
    sp = pm.possession_spells(f, segs)
    return len(sp) / (sum(b - a for a, b in segs) / FPS / 60)


bv = lab["ball"]
print(f"\n=== 2) decoder: prior P(A) {prior:.3f}, switch prob/frame {p_sw:.5f} ===")
print("temperature chosen without GT: full-match switch rate (team, alive frames) vs target ~%.1f/min" % POSS_PER_MIN)
rates = {}
for t in TEMPS:
    pr = decode(bv, P_all, P_free, t, PLAY)
    rates[t] = switches_per_min(pr, PLAY)
    print(f"  temp {t:.3f}: {rates[t]:.2f} switches/min, {spell_rate(pr, PLAY):.2f} spells/min, "
          f"D share {np.mean(pr[play] == D):.3f}")
TEMP = min(TEMPS, key=lambda t: abs(rates[t] - POSS_PER_MIN))
print(f"  -> temp = {TEMP:.3f}")
tick("decoder ready")

# ============================================================ 3) harness on the public window
VARIANTS = {
    "(a) exp-003": lambda v: predict(F, v, [(LO, HI)], "(a) exp-003 baseline"),
    "(b) FB6 hysteresis, hold in gaps": lambda v: hysteresis(v, P_all, [(LO, HI)]),
    "(c) HMM P_all, uninformative in gaps": lambda v: decode(v, P_all, None, TEMP, [(LO, HI)]),
    "(d) HMM P_all + P_free in gaps": lambda v: decode(v, P_all, P_free, TEMP, [(LO, HI)]),
    "(e) HMM P_both + P_free in gaps": lambda v: decode(v, P_both, P_free, TEMP, [(LO, HI)]),
    "(f) = (d) + Q10 D": lambda v: decode(v, P_all, P_free, TEMP, [(LO, HI)], q10=True),
}
donors = [s for s in range(LO + BLOCK, HALVES[0][1] - BLOCK + 1, BLOCK)]
donors += [s for s in range(KICKOFF_2H, HALVES[1][1] - BLOCK + 1, BLOCK)]
masks = []
for s in [None] + donors:
    vis = bv.copy()
    if s is not None:
        vis[LO:HI] &= bv[s:s + BLOCK]
    masks.append(vis)
res = {k: [] for k in VARIANTS}
for vis in masks:
    for k, fn in VARIANTS.items():
        r = pm.evaluate(gt, fn(vis))
        res[k].append((r["spell_f1_mean"], r["macro_f1"], r["n_pred_spells"]))
print("\n=== 3) public-window harness (19 donors; Δ and wins/losses paired vs (a) and vs (b)) ===")
print(f"{'method':<38} {'no gaps':>8} {'donors sF1':>12} {'Δa':>7} {'W/L a':>6} {'Δb':>7} {'W/L b':>6} {'macroF1':>8} {'spells':>7}")
ra = np.array(res["(a) exp-003"])[1:, 0]
rb = np.array(res["(b) FB6 hysteresis, hold in gaps"])[1:, 0]
for k, v in res.items():
    v = np.array(v)
    d = v[1:, 0]
    print(f"{k:<38} {v[0, 0]:8.3f} {d.mean():6.3f}±{d.std():.3f} {np.mean(d - ra):+7.3f} "
          f"{np.sum(d > ra):>2}/{np.sum(d < ra):<3} {np.mean(d - rb):+7.3f} {np.sum(d > rb):>2}/{np.sum(d < rb):<3} "
          f"{v[1:, 1].mean():8.3f} {v[1:, 2].mean():7.1f}")
tick("harness done")

# ============================================================ 4) full-match self-consistency (no GT)
# Hide the ball of every 5-min block with the pattern of the block 3 positions later (cyclic over
# the play blocks); compare the decoded team on the newly hidden alive frames with (i) the same
# decoder on the real ball and (ii) the exp-003 pseudo-label on the real ball.
print("\n=== 4) full-match self-consistency: newly hidden frames, agreement with real-ball outputs ===")
starts = [s for a, b in PLAY for s in range(a, b - BLOCK + 1, BLOCK)]
vis_h = bv.copy()
for i, s in enumerate(starts):
    d = starts[(i + 3) % len(starts)]
    vis_h[s:s + BLOCK] &= bv[d:d + BLOCK]
hidden = play & bv & ~vis_h
print(f"newly hidden frames: {hidden.sum()} ({hidden.sum() / play.sum():.1%} of play); "
      f"visible after hiding {vis_h[play].mean():.3f}")
ref = decode(bv, P_all, P_free, TEMP, PLAY)
pseudo = lab["team"]
for name, pv, pmiss in [("hold (HMM, uninformative in gaps)", P_all, None),
                        ("P_free in gaps", P_all, P_free)]:
    pr = decode(vis_h, pv, pmiss, TEMP, PLAY)
    m = hidden & (pr < 2) & (ref < 2)
    m2 = hidden & (pr < 2) & (pseudo >= 0)
    print(f"  {name:<36} vs real-ball decoder {np.mean(pr[m] == ref[m]):.3f}   "
          f"vs exp-003 pseudo-label {np.mean(pr[m2] == pseudo[m2]):.3f}")

print("\nfull-match sanity on the real ball:")
for name, pr in [("(a) exp-003", predict(F, bv, PLAY, "(a) exp-003 baseline")),
                 ("(d) HMM P_all + P_free", ref),
                 ("(f) (d) + Q10 D", decode(bv, P_all, P_free, TEMP, PLAY, q10=True))]:
    print(f"  {name:<26} {switches_per_min(pr, PLAY):5.2f} team switches/min  {spell_rate(pr, PLAY):5.2f} spells/min  "
          f"D share {np.mean(pr[play] == D):.3f}")
tick("finished")
