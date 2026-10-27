"""exp-020 (D-T1 + D-T5): joint H/A/D decoder with the team ensemble of v2 and the Metrica-trained
ball-free P(dead) of exp-019. Decoder D parameters come from Metrica (exp-019 LOGO episode F1);
nothing is chosen on the public window. Harness (19 donors, only 4 GT stoppages: read with care),
read-only stoppage-level scores on the public window, and full-match no-GT sanity.
    uv run python scripts/explore/exp020_hmm3.py
"""
from hmmlib import *  # noqa: F403
from hmm3 import viterbi3, dead_only, episode_scores, episodes  # noqa: E402

TEMP_V2 = 0.85
PRIOR_D = 0.352                      # Metrica dead share (exp-019)
D_PAR = dict(temp_d=1.0, min_dead_s=4.0, stops_per_min=0.6, mean_dead_s=15.0, bias=0.5)  # exp-019
ctx = Ctx()
z = np.load(os.path.join(OUT, "seed_ensemble_oof.npz"))
pb, pf = z["P_both"], z["P_free"]
p_dead = np.load(os.path.join(OUT, "metrica", "p_dead_metrica.npy"))
gt, N = ctx.gt, ctx.N
bm = ctx.tr.metros(ctx.tr.balon)
L, W = float(atd.CAMPO[0]), float(atd.CAMPO[1])
with np.errstate(invalid="ignore"):
    out_raw = (bm[:, 0] < -1) | (bm[:, 0] > L + 1) | (bm[:, 1] < -1) | (bm[:, 1] > W + 1)


def team_p(vis):
    return np.where(vis, pb, pf)


def v2(vis, segs=((LO, HI),)):
    return ctx.decode(vis, pb, pf, segs=segs, temp=TEMP_V2)


def overlay(vis, segs=((LO, HI),), **kw):
    """2-state team HMM, then the Metrica D decoded on its own and painted on top."""
    par = {**D_PAR, **kw}
    out = np.full(N, X, np.int8)
    for lo, hi in segs:
        t = ctx.viterbi(team_p(vis)[lo:hi], TEMP_V2)
        d = dead_only(p_dead[lo:hi], PRIOR_D, **par)
        out[lo:hi] = np.where(d, D, t)
    return out


def joint(vis, segs=((LO, HI),), ball_out=False, pdead=None, temp_t=TEMP_V2, **kw):
    par = {**D_PAR, **kw}
    pdd = p_dead if pdead is None else pdead
    out = np.full(N, X, np.int8)
    for lo, hi in segs:
        fd = (vis & out_raw)[lo:hi] if ball_out else None
        out[lo:hi] = viterbi3(team_p(vis)[lo:hi], pdd[lo:hi], ctx.prior, PRIOR_D, temp_t=temp_t,
                              force_dead=fd, **par)
    return out


masks = ctx.masks()
variants = {
    "v2 (team HMM + speed D)": v2,
    "overlay: team HMM + Metrica D": overlay,
    "joint H/A/D (Metrica D)": joint,
    "joint + ball-out forces D": lambda v: joint(v, ball_out=True),
    "  joint, bias 0": lambda v: joint(v, bias=0.0),
    "  joint, bias -0.5": lambda v: joint(v, bias=-0.5),
    "  joint, bias +1.0": lambda v: joint(v, bias=1.0),
    "  joint, min D 2 s": lambda v: joint(v, min_dead_s=2.0),
    "  joint, min D 6 s": lambda v: joint(v, min_dead_s=6.0),
    "  joint, temp_d 0.3": lambda v: joint(v, temp_d=0.3),
}
win = np.zeros(N, bool)
win[LO:HI] = True


def f1s(p):
    p_, g = p[LO:HI], gt[LO:HI]
    return [2 * np.sum((p_ == k) & (g == k)) / max(np.sum(p_ == k) + np.sum(g == k), 1) for k in (0, 1, 2)]


if __name__ == "__main__":
    print("=== harness (19 donors; only 4 GT stoppages in the window) ===")
    res = ctx.harness(variants)
    print("\nper-class F1 (mean over donors) H / A / D, and read-only stoppage scores with the real ball:")
    for k in ("v2 (team HMM + speed D)", "overlay: team HMM + Metrica D", "joint H/A/D (Metrica D)", "joint + ball-out forces D"):
        r = np.mean([f1s(variants[k](v)) for v in masks[1:]], 0)
        p0 = variants[k](masks[0])
        es = episode_scores(gt == D, p0 == D, win)
        print(f"  {k:<34} {r[0]:.3f} / {r[1]:.3f} / {r[2]:.3f} | public: {es['n_pred']} stoppages vs {es['n_true']}, "
              f"P {es['prec']:.2f} R {es['rec']:.2f}, start err {es['start_err']:.1f}s end err {es['end_err']:.1f}s")

    print("\nfull-match sanity (real ball, graded halves; no GT):")
    graded = np.zeros(N, bool)
    for a, b in HALVES:
        graded[a:b] = True
    mins = graded.sum() / FPS / 60
    for k, fn in (("v2", lambda: v2(ctx.bv, HALVES)), ("joint", lambda: joint(ctx.bv, HALVES)),
                  ("joint + ball-out", lambda: joint(ctx.bv, HALVES, ball_out=True))):
        p = fn()
        f = pm.fill_abstentions(p, HALVES)
        sp = pm.possession_spells(f, HALVES)
        ne = len(episodes((p == D) & graded))
        sw = sum(np.sum(np.diff(x[x < 2]) != 0) for x in (p[a:b] for a, b in HALVES))
        print(f"  {k:<18} D share {np.mean(p[graded] == D):.3f}  stoppages/min {ne / mins:.2f}  "
              f"possessions/min {len(sp) / mins:.2f}  team switches/min {sw / mins:.2f}  "
              f"mean possession {np.mean([b - a for a, b, _ in sp]) / FPS:.1f}s")
    np.save(os.path.join(OUT, "exp020_joint_full.npy"), joint(ctx.bv, HALVES))
