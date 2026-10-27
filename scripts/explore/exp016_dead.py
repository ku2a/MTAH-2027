"""exp-016: full model = exp-013 team HMM + a learned dead-ball (D) model with everything useful.

D model (no GT anywhere):
  pseudo-labels  D+ : ball visible and > 0.5 m outside the pitch; 1-5 s after a strong whistle
                      (exp-006); the 2nd-half pre-kickoff stretch (graded, all dead).
                 D- : clear-control frames (exp-003) with the ball inside the pitch, not within 5 s
                      after a strong whistle.
  features       ball-FREE only (so it works in ball gaps): all FE families (exp-012), mean player
                 speed / stopped fraction rolled at 1/3/8/20 s (past, centred, future), time since
                 the last strong whistle, Smart Tagging set-piece / goal columns (exp-014).
  decoding       2-state alive/dead Viterbi on out-of-fold P(D) (blocked folds, public window never
                 in training); switch prob from ~1.2 stoppages per minute (~110 per match, a priori);
                 log-odds bias chosen WITHOUT GT so that the full-match D share is ~30% (notes: 25-35%).
                 Ball visible and > 1 m outside the pitch forces D.
Final label: D where dead, else the team from the exp-013 (e) HMM.
    uv run python scripts/explore/exp016_dead.py
"""
from hmmlib import *  # noqa: F403

FREE = ["goalside", "shape", "convergence", "graph_intra", "space", "leadlag", "sync", "tda", "multiscale"]
STOPPAGES_PER_MIN = 1.2
D_TARGET = 0.30
OUT_MARGIN_LABEL, OUT_MARGIN_RULE = 0.5, 1.0  # m
GRADED = [(a, b) for a, b in HALVES]

ctx = Ctx()
tr, lab, N = ctx.tr, ctx.lab, ctx.N
gt, bv = ctx.gt, ctx.bv
base = np.load(os.path.join(OUT, "fe_combine_oof.npz"))
P_both, P_free = base["P_both"], base["P_free"]
graded = np.zeros(N, bool)
for a, b in GRADED:
    graded[a:b] = True
pub = np.zeros(N, bool)
pub[LO - MARGIN:HI + MARGIN] = True

# ------------------------------------------------------------------ features
X_free, _ = load_families(FREE)
X_tag, tag_names = load_families(["tagging"])
keep = [i for i, n in enumerate(tag_names) if any(k in n for k in ("set_pieces", ":sp_", "goals"))]
X_tag = X_tag[:, keep]
spd = np.nanmean(tr.velocidad, 1)
okv = np.isfinite(tr.velocidad)
stopped = np.where(okv.sum(1) > 0, ((tr.velocidad < 1.0) & okv).sum(1) / np.maximum(okv.sum(1), 1), np.nan)
roll = []
for sig in (spd, stopped):
    s = pd.Series(sig)
    for w_s in (1, 3, 8, 20):
        w_ = w_s * FPS
        roll += [s.rolling(w_, min_periods=1).mean().values,                       # past
                 s.rolling(w_, center=True, min_periods=1).mean().values,          # centred
                 s[::-1].rolling(w_, min_periods=1).mean().values[::-1]]           # future
wh = ctx.F.whistles
last_w = np.full(N, -10 ** 9)
last_w[wh] = wh
last_w = np.maximum.accumulate(last_w)
since_w = np.minimum((np.arange(N) - last_w) / FPS, 30.0)
X_d = np.column_stack([X_free, X_tag, np.column_stack(roll), since_w]).astype(np.float32)
del X_free
tick(f"D features: {X_d.shape[1]}")

# ------------------------------------------------------------------ pseudo-labels
bm = tr.metros(tr.balon)
L, W = float(atd.CAMPO[0]), float(atd.CAMPO[1])


def outside(margin):
    with np.errstate(invalid="ignore"):
        return bv & ((bm[:, 0] < -margin) | (bm[:, 0] > L + margin) | (bm[:, 1] < -margin) | (bm[:, 1] > W + margin))


after_w = (since_w >= 1) & (since_w <= 5)
pos = graded & (outside(OUT_MARGIN_LABEL) | after_w)
pos[HALVES[1][0]:KICKOFF_2H] = True
neg = graded & lab["confident"] & bv & ~outside(0) & ~(since_w <= 5)
fit = (pos | neg) & ~pub
y = pos.astype(np.int8)
print(f"pseudo-labels (outside public window): D+ {np.sum(pos & ~pub)}  D- {np.sum(neg & ~pub)}")

p_d = np.full(N, np.nan, np.float32)
sub = np.zeros(N, bool)
sub[::STEP] = True
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
for k in range(5):
    trn = np.flatnonzero(fit & sub & (ctx.fold != k))
    te = np.flatnonzero(graded & (ctx.fold == k))
    clf = HistGradientBoostingClassifier(max_iter=200, random_state=0).fit(X_d[trn], y[trn])
    p_d[te] = clf.predict_proba(X_d[te])[:, 1]
np.save(os.path.join(OUT, "exp016_pD.npy"), p_d)
tick("D model done")
w = np.zeros(N, bool)
w[LO:HI] = True
from sklearn.metrics import roc_auc_score  # noqa: E402
print(f"read-only GT: AUC of P(D) for D vs alive in the public window {roc_auc_score(gt[w] == 2, p_d[w]):.3f}; "
      f"speed rule as a score {roc_auc_score(gt[w] == 2, -pd.Series(spd).rolling(75, center=True, min_periods=1).mean().values[w]):.3f}")

# ------------------------------------------------------------------ alive/dead decoder
P_SW_D = 2 * STOPPAGES_PER_MIN / 60 / FPS


def viterbi_bin(p, prior, p_sw, temp, bias):
    p = np.clip(np.where(np.isfinite(p), p, prior), CLIP, 1 - CLIP)
    l1 = temp * (np.log(p / prior) + bias)
    l0 = temp * np.log((1 - p) / (1 - prior))
    ls, lc = np.log(p_sw), np.log(1 - p_sw)
    n = len(p)
    back = np.zeros((n, 2), bool)
    v0, v1 = l0[0], l1[0]
    for i in range(1, n):
        s0, o0 = v0 + lc, v1 + ls
        s1, o1 = v1 + lc, v0 + ls
        back[i, 0], back[i, 1] = o0 > s0, o1 > s1
        v0, v1 = max(s0, o0) + l0[i], max(s1, o1) + l1[i]
    out = np.zeros(n, bool)
    s = int(v1 > v0)
    for i in range(n - 1, -1, -1):
        out[i] = s
        if back[i, s]:
            s = 1 - s
    return out


prior_d = np.mean(y[fit])


def dead_mask(vis, segs, bias, ball_rule=True):
    out_rule = vis & outside(OUT_MARGIN_RULE)
    dead = np.zeros(N, bool)
    for lo, hi in segs:
        p = p_d[lo:hi].copy()
        if ball_rule:
            p[out_rule[lo:hi]] = 1 - CLIP
        dead[lo:hi] = viterbi_bin(p, prior_d, P_SW_D, TEMP, bias)
    return dead


print(f"\n=== bias chosen without GT: full-match D share target {D_TARGET} (graded frames) ===")
shares = {}
for bias in (-3, -2, -1, 0, 1, 2):
    dm = dead_mask(bv, GRADED, bias)
    ep = sum(np.sum(np.diff(dm[a:b].astype(int)) == 1) for a, b in GRADED)
    shares[bias] = dm[graded].mean()
    print(f"  bias {bias:+d}: D share {shares[bias]:.3f}  dead episodes/min {ep / (graded.sum() / FPS / 60):.2f}")
BIAS = min(shares, key=lambda b: abs(shares[b] - D_TARGET))
print(f"  -> bias {BIAS:+d}")


def full_pred(vis, segs, bias=BIAS, ball_rule=True):
    team = ctx.decode(vis, P_both, P_free, segs)       # team HMM of exp-013 (e) (+ speed D)
    team = np.where(team == D, X, team)                # drop the speed-rule D...
    for lo, hi in segs:                                # ...and refill those frames with the HMM team
        t = ctx.viterbi(np.where(vis, P_both, P_free)[lo:hi])
        team[lo:hi] = t
    dead = dead_mask(vis, segs, bias, ball_rule)
    return np.where(dead, D, team).astype(np.int8)


def f1s(p):
    p, g = p[LO:HI], gt[LO:HI]
    return [2 * np.sum((p == k) & (g == k)) / (np.sum(p == k) + np.sum(g == k)) for k in (0, 1, 2)]


print("\n=== harness (19 donors; Δ paired vs exp-013 (e)) ===")
variants = {
    "(e) exp-013": lambda v: ctx.decode(v, P_both, P_free),
    "(f) exp-013 + Q10": lambda v: ctx.decode(v, P_both, P_free, q10=True),
    "(j) team HMM + D model (no ball rule)": lambda v: full_pred(v, [(LO, HI)], ball_rule=False),
    "(k) team HMM + D model + ball-out rule": lambda v: full_pred(v, [(LO, HI)]),
}


def rule_d(vis, whistle=True):
    pred = ctx.decode(vis, P_both, P_free)
    extra = vis & outside(OUT_MARGIN_RULE)
    if whistle:
        extra |= (since_w >= 1) & (since_w <= 4)
    pred[extra & (pred != X)] = D
    return pred


variants["(l) (e) + ball-out rule D"] = lambda v: rule_d(v, whistle=False)
variants["(m) (e) + ball-out + whistle 1-4 s D"] = lambda v: rule_d(v)
for b in (BIAS - 1, BIAS + 1):
    variants[f"    sensitivity: (k) with bias {b:+d}"] = (lambda bb: (lambda v: full_pred(v, [(LO, HI)], bias=bb)))(b)
ctx.harness(variants)
masks = ctx.masks()[1:]
print("\nper-class F1 (mean over donors): H / A / D")
for k in ("(e) exp-013", "(f) exp-013 + Q10", "(k) team HMM + D model + ball-out rule",
          "(l) (e) + ball-out rule D", "(m) (e) + ball-out + whistle 1-4 s D"):
    r = np.mean([f1s(variants[k](v)) for v in masks], 0)
    print(f"  {k:<42} {r[0]:.3f} / {r[1]:.3f} / {r[2]:.3f}")

print("\nfull-match sanity (real ball, graded frames incl. 2nd-half pre-kickoff):")
fp = full_pred(bv, GRADED)
f = pm.fill_abstentions(fp, GRADED)
sp = pm.possession_spells(f, GRADED)
print(f"  (k): D share {np.mean(fp[graded] == D):.3f}, possessions/min {len(sp) / (graded.sum() / FPS / 60):.2f}, "
      f"mean possession {np.mean([b - a for a, b, _ in sp]) / FPS:.1f} s, X frames {np.sum(fp[graded] == X)}")
np.save(os.path.join(OUT, "exp016_full_pred.npy"), fp)
tick("finished")
