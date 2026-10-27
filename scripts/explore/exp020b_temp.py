"""exp-020b: joint H/A/D decoder with the D parameters chosen on Metrica by the spellF1 proxy
(temp_d 0.3, min 4 s, bias -0.5); re-select the team temperature with the v2 no-GT criterion
(full-match possessions/min closest to 3.0). Harness printed for information only.
    uv run python scripts/explore/exp020b_temp.py
"""
import exp020_hmm3 as e  # noqa: F401  (runs exp-020 first; cheap)
from exp020_hmm3 import *  # noqa: F403

D_SPELL = dict(temp_d=0.3, min_dead_s=4.0, stops_per_min=1.0, mean_dead_s=15.0, bias=-0.5)
graded = np.zeros(N, bool)
for a, b in HALVES:
    graded[a:b] = True
mins = graded.sum() / FPS / 60
print("\n=== team temperature sweep, joint decoder with Metrica-spellF1 D parameters ===")
rates, hv = {}, {}
for t in (0.85, 1.0, 1.5, 2.0, 3.0, 4.0):
    p = joint(ctx.bv, HALVES, temp_t=t, **D_SPELL)
    f = pm.fill_abstentions(p, HALVES)
    sp = pm.possession_spells(f, HALVES)
    sw = sum(np.sum(np.diff(x[x < 2]) != 0) for x in (p[a:b] for a, b in HALVES))
    rates[t] = len(sp) / mins
    h = [pm.evaluate(gt, joint(v, temp_t=t, **D_SPELL)) for v in masks[1:]]
    hv[t] = np.array([x["spell_f1_mean"] for x in h])
    print(f"  temp_t {t:4.2f}: full match possessions/min {rates[t]:.2f}, switches/min {sw / mins:.2f}, D share "
          f"{np.mean(p[graded] == D):.3f} | harness {hv[t].mean():.3f}±{hv[t].std():.3f} "
          f"macroF1 {np.mean([x['macro_f1'] for x in h]):.3f} spells {np.mean([x['n_pred_spells'] for x in h]):.1f}", flush=True)
T = min(rates, key=lambda t: abs(rates[t] - 3.0))
print(f"-> no-GT choice: temp_t {T}")
