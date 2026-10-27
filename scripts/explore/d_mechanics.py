"""exp-018: how much is a D worth to spellF1 depending on its *shape* (metric mechanics, P2 prelude).

Team labels: the submission_v2 ensemble team HMM (temperature 0.85). Only the D layer changes:
GT D episodes (oracle) degraded in controlled ways (shrunk to a core, shifted, partially missed)
plus false D episodes injected into live play. Scored on the 19-donor gap harness (exp-007).
The public GT is used here as a *template of the metric mechanics*, not to choose parameters:
nothing from this script feeds the submission.
    uv run python scripts/explore/d_mechanics.py
"""
from hmmlib import *  # noqa: F403

TEMP_V2 = 0.85
ctx = Ctx()
z = np.load(os.path.join(OUT, "seed_ensemble_oof.npz"))
pb, pf = z["P_both"], z["P_free"]
gt = ctx.gt
masks = ctx.masks()[1:]
w = slice(LO, HI)


def team_only(vis):
    out = np.full(ctx.N, X, np.int8)
    out[w] = ctx.viterbi(np.where(vis, pb, pf)[w], TEMP_V2)
    return out


teams = [team_only(v) for v in masks]
gtd = gt == D
e_ =np.diff(np.concatenate(([0], gtd[w].astype(np.int8), [0])))
eps = [(s + LO, t + LO) for s, t in zip(np.flatnonzero(e_ == 1), np.flatnonzero(e_ == -1))]
print(f"GT D episodes in the window: {len(eps)}, durations s: {[round((b - a) / FPS, 1) for a, b in eps]}")
before_after = []
for a, b in eps:
    tb, ta = gt[a - 1], gt[b] if b < HI else -1
    before_after.append("same" if tb == ta else "change")
print(f"team before/after each GT D: {before_after}")
alive_gt = (gt < 2)
alive_gt[:LO] = False
alive_gt[HI:] = False


def snap(p, k_s=8):
    """Move a team switch that happens within k_s seconds of a D run onto the D boundary
    (what a joint H/A/D decoder does: switching through D is free)."""
    p = p.copy()
    k = int(k_s * FPS)
    e_ = np.diff(np.concatenate(([0], (p == D).astype(np.int8), [0])))
    for a, b in zip(np.flatnonzero(e_ == 1), np.flatnonzero(e_ == -1)):
        if a == 0 or b >= len(p):
            continue
        tb, ta = p[a - 1], p[b]
        if tb >= 2 or ta >= 2:
            continue
        # after the D: a short run of tb then a switch -> relabel it as the next team
        j = b
        while j < min(b + k, len(p)) and p[j] == ta:
            j += 1
        if j < min(b + k, len(p)) and p[j] < 2 and p[j] != ta:
            p[b:j] = p[j]
        # before the D: a short run of a different team right before it
        j = a - 1
        while j > max(a - k, 0) and p[j] == tb:
            j -= 1
        if j > max(a - k, 0) and p[j] < 2 and p[j] != tb:
            p[j + 1:a] = p[j]
    return p


def score(dmask_fn, name, n_rep=1, snapped=False):
    res = []
    for r in range(n_rep):
        rng = np.random.default_rng(r)
        for t in teams:
            p = t.copy()
            p[dmask_fn(rng)] = D
            if snapped:
                p = snap(p)
            m = pm.evaluate(gt, p)
            res.append((m["spell_f1_mean"], m["macro_f1"]))
    res = np.array(res)
    name = name + (" [snapped]" if snapped else "")
    print(f"  {name:<62} spellF1 {res[:, 0].mean():.3f}±{res[:, 0].std():.3f}   macroF1 {res[:, 1].mean():.3f}", flush=True)
    return res[:, 0].mean()


def mask_from(episodes):
    m = np.zeros(ctx.N, bool)
    for a, b in episodes:
        m[max(a, LO):min(b, HI)] = True
    return m


def false_eps(rng, rate_per_min, length_s):
    """Random D episodes fully inside GT-alive spells (rate per minute of window)."""
    n = rng.poisson(rate_per_min * (HI - LO) / FPS / 60)
    L = int(length_s * FPS)
    out = []
    cand = np.flatnonzero(alive_gt)
    for _ in range(n):
        for _try in range(50):
            s = int(rng.choice(cand))
            if alive_gt[s:s + L].all():
                out.append((s, s + L))
                break
    return out


print("\n=== team = v2 ensemble HMM; D layer varied (harness, 19 donors) ===")
score(lambda r: np.zeros(ctx.N, bool), "no D at all")
score(lambda r: ctx.F.slow & (np.arange(ctx.N) >= LO) & (np.arange(ctx.N) < HI), "v2: speed rule D (3 s mean < 1 m/s)")
score(lambda r: gtd, "oracle: GT D")
for f in (0.75, 0.5, 0.25, 0.1):
    core = [(int(a + (b - a) * (1 - f) / 2), int(b - (b - a) * (1 - f) / 2)) for a, b in eps]
    score(lambda r, c=core: mask_from(c), f"GT D shrunk to central {int(f * 100)}%")
for sh in (-3, -1, 1, 3):
    score(lambda r, s=sh: mask_from([(a + s * FPS, b + s * FPS) for a, b in eps]), f"GT D shifted {sh:+d} s")
for k in (1, 2):
    score(lambda r, kk=k: mask_from([e for e in eps if r.random() > kk / 4]), f"GT D, each episode dropped w.p. {k}/4", n_rep=5)
for rate in (0.5, 1.0):
    for L in (2, 5, 10):
        score(lambda r, ra=rate, l=L: gtd | mask_from(false_eps(r, ra, l)), f"GT D + false D {L:>2} s at {rate}/min", n_rep=5)
win = (np.arange(ctx.N) >= LO) & (np.arange(ctx.N) < HI)
score(lambda r: gtd | (ctx.F.slow & win), "GT D ∪ speed rule")

print("\n=== same, with team switches snapped onto D boundaries (joint-decoding proxy) ===")
score(lambda r: ctx.F.slow & win, "v2: speed rule D", snapped=True)
score(lambda r: gtd, "oracle: GT D", snapped=True)
for f in (0.75, 0.5, 0.25, 0.1):
    core = [(int(a + (b - a) * (1 - f) / 2), int(b - (b - a) * (1 - f) / 2)) for a, b in eps]
    score(lambda r, c=core: mask_from(c), f"GT D shrunk to central {int(f * 100)}%", snapped=True)
for rate in (0.5, 1.0):
    for L in (2, 5, 10):
        score(lambda r, ra=rate, l=L: gtd | mask_from(false_eps(r, ra, l)), f"GT D + false D {L:>2} s at {rate}/min", n_rep=5, snapped=True)
