"""exp-014: add the Smart Tagging family (Q6) and the split velocity components (ball_kin2) to the
exp-013 pipeline (GBM -> 2-state HMM) and measure them with the same harness and self-consistency
test. Baseline probabilities come from fe_combine.py (out/explore/fe_combine_oof.npz).
    uv run python scripts/explore/exp014_eval.py
"""
from hmmlib import *  # noqa: F403

FREE = ["goalside", "shape", "convergence", "graph_intra", "space", "leadlag", "sync", "tda", "multiscale"]
BALL = ["ball_pressure", "ball_structure", "ball_space", "ball_graph", "ball_motion"]

ctx = Ctx()
base = np.load(os.path.join(OUT, "fe_combine_oof.npz"))
P_free, P_both = base["P_free"], base["P_both"]
tick("context ready")

X_free, _ = load_families(FREE)
X_tag, _ = load_families(["tagging"])
X_ball, _ = load_families(BALL)
X_kin, _ = load_families(["ball_kin2"])

print("=== GBM out-of-fold (fit on every 5th frame) ===")
ctx.scores(P_free, "ball-free (exp-013)")
P_free_t = ctx.oof(np.concatenate([X_free, X_tag], 1))
ctx.scores(P_free_t, "ball-free + tagging")
ctx.scores(P_both, "everything (exp-013)")
X_all = np.concatenate([X_free, X_ball], 1)
del X_ball
P_both_k = ctx.oof(np.concatenate([X_all, X_kin], 1))
ctx.scores(P_both_k, "everything + ball_kin2")
P_both_kt = ctx.oof(np.concatenate([X_all, X_kin, X_tag], 1))
ctx.scores(P_both_kt, "everything + ball_kin2 + tagging")
np.savez_compressed(os.path.join(OUT, "exp014_oof.npz"), P_free_t=P_free_t, P_both_k=P_both_k, P_both_kt=P_both_kt)
tick("models done")

print("\n=== harness (19 donors; Δ paired vs exp-013 (e)) ===")
ctx.harness({
    "(e) exp-013: P_both + P_free": lambda v: ctx.decode(v, P_both, P_free),
    "(g) P_both + P_free+tagging": lambda v: ctx.decode(v, P_both, P_free_t),
    "(h) P_both+kin2 + P_free": lambda v: ctx.decode(v, P_both_k, P_free),
    "(i) P_both+kin2+tag + P_free+tag": lambda v: ctx.decode(v, P_both_kt, P_free_t),
})
tick("harness done")

print("\n=== full-match self-consistency (newly hidden frames) ===")
ctx.self_consistency({
    "(e) exp-013": (P_both, P_free),
    "(g) tagging in gaps": (P_both, P_free_t),
    "(i) kin2 + tagging": (P_both_kt, P_free_t),
})
tick("finished")
