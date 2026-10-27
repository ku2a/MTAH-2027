"""Re-select the HMM temperature with the exp-013 no-GT criterion (full-match team switches per
minute closest to ~3/min, the literature possession rate) on a finer grid, for the seed-ensemble
probabilities and for seed 0; then report the public window and the harness once. (exp-017)
    uv run python scripts/explore/temp_select.py
"""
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

ctx = Ctx()
TEMPS = [0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.85, 1.0]
z = np.load(os.path.join(OUT, "seed_ensemble_oof.npz"))
pf, pb = z["P_free"], z["P_both"]
minutes = sum(b - a for a, b in periods) / FPS / 60
masks = ctx.masks()
rates = {}
print("full-match (no GT): team switches/min and possessions/min per temperature")
for t in TEMPS:
    pr = ctx.decode(ctx.bv, pb, pf, segs=periods, temp=t)
    sw = sum(np.sum(np.diff(x[x < 2]) != 0) for x in (pr[a:b] for a, b in periods))
    f = pm.fill_abstentions(pr, periods)
    rates[t] = sw / minutes
    print(f"  temp {t:.2f}: {rates[t]:.2f} switches/min, {len(pm.possession_spells(f, periods)) / minutes:.2f} possessions/min")
T = min(TEMPS, key=lambda t: abs(rates[t] - 3.0))
print(f"-> temperature {T:.2f} (closest to 3 switches/min); evaluated once:")
r = pm.evaluate(ctx.gt, ctx.decode(ctx.bv, pb, pf, segs=periods, temp=T))
h = [pm.evaluate(ctx.gt, ctx.decode(v, pb, pf, temp=T))["spell_f1_mean"] for v in masks[1:]]
print(f"  ensemble @ {T:.2f}: public spellF1 {r['spell_f1_mean']:.3f} macroF1 {r['macro_f1']:.3f} spells {r['n_pred_spells']} | harness {np.mean(h):.3f}±{np.std(h):.3f}")
