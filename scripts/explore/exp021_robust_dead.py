"""exp-021: Metrica dead-ball model made robust to our tracker (structured player dropout +
duplicates), then the joint H/A/D decoder again. Metrica training set = clean + truncated copy
(camera-like dropout with our visible-player counts); our features computed after dedupe.
    uv run python scripts/explore/exp021_robust_dead.py
"""
from exp020_hmm3 import *  # noqa: F403
from metrica_lib import load_game, PITCH  # noqa: E402
from deadlib import dead_features, dedupe, truncate_like  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

FD = os.path.join(OUT, "metrica")
D_SPELL = dict(temp_d=0.3, min_dead_s=4.0, stops_per_min=1.0, mean_dead_s=15.0, bias=-0.5)
nvis = np.isfinite(ctx.tr.xy[..., 0]).sum(1)
counts = nvis[ctx.play]
games = {g: load_game(g) for g in (1, 2, 3)}


def cached(name, fn):
    path = os.path.join(FD, f"feat_{name}.npz")
    if not os.path.exists(path):
        np.savez_compressed(path, X=fn().values.astype(np.float32))
    return np.load(path)["X"]


Fc = {g: cached(f"game{g}", None) for g in games}
Ft = {g: cached(f"game{g}_trunc", lambda gg=games[g]: dead_features(
    truncate_like(gg.xy, counts, rng=np.random.default_rng(gg.gid)), gg.team, PITCH)) for g in games}
tick("metrica truncated features")
team_o = ctx.tr.equipo.astype(np.int8)
Fo_dd = cached("barath_dedupe", lambda: dead_features(dedupe(ctx.tr.metros(ctx.tr.xy), team_o), team_o, atd.CAMPO))
Fo = cached("barath", None)
tick("our dedupe features")


def fit(gids, sets):
    X = np.concatenate([S[k][games[k].period > 0][::5] for k in gids for S in sets])
    y = np.concatenate([games[k].dead[games[k].period > 0][::5] for k in gids for S in sets])
    return HistGradientBoostingClassifier(max_iter=300, random_state=0).fit(X, y)


print("\nMetrica LOGO AUC (test clean / test truncated) and mean P vs true share on truncated:")
for gid, g in games.items():
    pl = g.period > 0
    trn = [k for k in games if k != gid]
    for name, sets in (("clean", (Fc,)), ("clean+trunc", (Fc, Ft))):
        clf = fit(trn, sets)
        pt = clf.predict_proba(Ft[gid][pl])[:, 1]
        print(f"  game {gid} train {name:<12}: {roc_auc_score(g.dead[pl], clf.predict_proba(Fc[gid][pl])[:, 1]):.3f} / "
              f"{roc_auc_score(g.dead[pl], pt):.3f}   mean P {pt.mean():.3f} vs {g.dead[pl].mean():.3f}")

bmm = np.where(np.isfinite(bm), bm, np.nan)
bspd = pd.Series(np.hypot(*np.gradient(bmm, axis=0).T) * FPS).rolling(5, center=True, min_periods=1).median().values
alive_sure = ctx.play & ctx.bv & (bspd > 8) & (bspd < 40)
graded = np.zeros(N, bool)
for a, b in HALVES:
    graded[a:b] = True
P = {"A clean model, raw ours (exp-019)": p_dead}
for name, sets, F_our in (("B clean model, deduped ours", (Fc,), Fo_dd),
                          ("C clean+trunc model, raw ours", (Fc, Ft), Fo),
                          ("D clean+trunc model, deduped ours", (Fc, Ft), Fo_dd)):
    P[name] = fit(list(games), sets).predict_proba(F_our)[:, 1].astype(np.float32)
nv_dd = np.isfinite(dedupe(ctx.tr.metros(ctx.tr.xy), team_o)[..., 0]).sum(1) if False else nvis
print("\nour match: read-only window AUC | P(dead) on surely-alive frames by visible players | full-match D (joint)")
for name, p in P.items():
    by = " ".join(f"{np.nanmean(p[alive_sure & (nvis >= a) & (nvis < b)]):.2f}" for a, b in ((16, 19), (19, 21), (21, 23), (23, 99)))
    dec = joint(ctx.bv, HALVES, pdead=p, **D_SPELL)
    r = np.corrcoef(*[[x[s:s + BLOCK].mean() for a, b in PLAY for s in range(a, b, BLOCK)] for x in ((dec == D), ctx.bv)])[0, 1]
    print(f"  {name:<36} AUC {roc_auc_score(gt[LO:HI] == D, p[LO:HI]):.3f} | 16-18 / 19-20 / 21-22 / 23+: {by} | "
          f"D share {np.mean(dec[graded] == D):.3f}, stoppages/min {len(episodes((dec == D) & graded)) / (graded.sum() / FPS / 60):.2f}, "
          f"corr(block D, ball vis) {r:.2f}", flush=True)
    np.save(os.path.join(FD, f"p_dead_{name[0]}.npy"), p)

print("\n=== harness (19 donors) ===")
ctx.harness({"v2": v2, **{f"joint, P(dead) {k}": (lambda v, pp=p: joint(v, pdead=pp, **D_SPELL)) for k, p in P.items()}})
