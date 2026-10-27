"""exp-021c: ball visibly out of the pitch as hard evidence of D in the joint decoder, with the
clean+trunc Metrica model (exp-021 D). Requires the ball > 1 m outside for >= 0.5 s in a row.
Counts the stoppages the rule creates that the model alone did not have (false-alarm risk).
    uv run python scripts/explore/exp021c_ballout.py
"""
from exp020_hmm3 import *  # noqa: F403

D_SPELL = dict(temp_d=0.3, min_dead_s=4.0, stops_per_min=1.0, mean_dead_s=15.0, bias=-0.5)
pD = np.load(os.path.join(OUT, "metrica", "p_dead_D.npy"))
s = pd.Series(out_raw & ctx.bv)
run = s.groupby(s.ne(s.shift()).cumsum()).transform("size").values
out_persist = (out_raw & ctx.bv) & (run >= FPS // 2)


def joint_out(vis, segs=((LO, HI),), rule=None):
    o = np.full(N, X, np.int8)
    for lo, hi in segs:
        fd = None if rule is None else (vis & rule)[lo:hi]
        o[lo:hi] = viterbi3(team_p(vis)[lo:hi], pD[lo:hi], ctx.prior, PRIOR_D, temp_t=TEMP_V2, force_dead=fd, **D_SPELL)
    return o


graded = np.zeros(N, bool)
for a, b in HALVES:
    graded[a:b] = True
base = joint_out(ctx.bv, HALVES)
for name, rule in (("any frame out", out_raw), ("out >= 0.5 s", out_persist)):
    p = joint_out(ctx.bv, HALVES, rule)
    new = [e for e in episodes((p == D) & graded) if not (base[e[0]:e[1]] == D).any()]
    print(f"{name}: D share {np.mean(p[graded] == D):.3f} (model alone {np.mean(base[graded] == D):.3f}); "
          f"stoppages {len(episodes((p == D) & graded))} vs {len(episodes((base == D) & graded))}; "
          f"new stoppages not overlapping the model's: {len(new)}, durations {[round((b - a) / FPS, 1) for a, b in new][:15]}")
print("\n=== harness ===")
ctx.harness({"joint, model D": lambda v: joint_out(v),
             "joint, model D + ball out (any)": lambda v: joint_out(v, rule=out_raw),
             "joint, model D + ball out >= 0.5 s": lambda v: joint_out(v, rule=out_persist)})
for name, rule in (("model D", None), ("+ out >= 0.5 s", out_persist)):
    p0 = joint_out(ctx.bv, rule=rule)
    es = episode_scores(gt == D, p0 == D, win)
    print(f"public read-only, {name}: {es['n_pred']} stoppages vs {es['n_true']}, P {es['prec']:.2f} R {es['rec']:.2f}, "
          f"start err {es['start_err']:.1f}s end err {es['end_err']:.1f}s")
