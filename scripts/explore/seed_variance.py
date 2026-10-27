"""How much do the public-window score and the harness move with the GBM seed? And does a seed
ensemble (mean of the 5 seeds' probabilities) fix it? (exp-017)

Same pipeline as scripts/make_submission.py (detected periods, exp-013 (e) model), retrained with
5 seeds. Reports the official metrics on the public window (real ball) and the gap-injection harness
mean for each seed. Only aggregates are printed.
    uv run python scripts/explore/seed_variance.py
"""
import sys
import featlib
from mtah_2027 import atd
from mtah_2027.periods import detect_periods
from whistle_detect import detect

tr = featlib.load_tracking()
ev = detect(25)
wh = ev[(ev.max_contrast >= 35) & (ev.max_harm >= 20) & (ev.dur_s >= 0.4)].frame.values
periods = detect_periods(tr.metros(tr.xy), tr.velocidad, tr.equipo, tuple(atd.CAMPO), wh)
featlib.PLAY = periods
featlib.HALVES = periods
from hmmlib import *  # noqa: E402,F403

FREE = ["goalside", "shape", "convergence", "graph_intra", "space", "leadlag", "sync", "tda", "multiscale"]
BALL = ["ball_pressure", "ball_structure", "ball_space", "ball_graph", "ball_motion"]
ctx = Ctx()
X_free, _ = load_families(FREE)
X_all = np.concatenate([X_free, load_families(BALL)[0]], 1)
masks = ctx.masks()
rows, PF, PB = [], [], []
for seed in range(5):
    pf = ctx.oof(X_free, seed=seed)
    pb = ctx.oof(X_all, seed=seed)
    PF.append(pf)
    PB.append(pb)
    pred = ctx.decode(ctx.bv, pb, pf, segs=periods)
    r = pm.evaluate(ctx.gt, pred)
    h = [pm.evaluate(ctx.gt, ctx.decode(v, pb, pf))["spell_f1_mean"] for v in masks[1:]]
    rows.append((seed, r["spell_f1_mean"], r["macro_f1"], r["n_pred_spells"], np.mean(h), np.std(h)))
    print(f"seed {seed}: public spellF1 {r['spell_f1_mean']:.3f} macroF1 {r['macro_f1']:.3f} spells {r['n_pred_spells']} | "
          f"harness {np.mean(h):.3f}±{np.std(h):.3f}", flush=True)
a = np.array(rows)
print(f"over seeds: public spellF1 {a[:, 1].mean():.3f}±{a[:, 1].std():.3f} (min {a[:, 1].min():.3f} max {a[:, 1].max():.3f}); "
      f"macroF1 {a[:, 2].mean():.3f}±{a[:, 2].std():.3f}; harness {a[:, 4].mean():.3f}±{a[:, 4].std():.3f}")

# seed ensemble: average the probabilities of the 5 seeds
pf, pb = np.mean(PF, 0), np.mean(PB, 0)
np.savez_compressed(os.path.join(OUT, "seed_ensemble_oof.npz"), P_free=pf, P_both=pb)
r = pm.evaluate(ctx.gt, ctx.decode(ctx.bv, pb, pf, segs=periods))
h = [pm.evaluate(ctx.gt, ctx.decode(v, pb, pf))["spell_f1_mean"] for v in masks[1:]]
print(f"ENSEMBLE of 5 seeds: public spellF1 {r['spell_f1_mean']:.3f} macroF1 {r['macro_f1']:.3f} spells {r['n_pred_spells']} | "
      f"harness {np.mean(h):.3f}±{np.std(h):.3f}")
