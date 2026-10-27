"""exp-020d: does the Metrica P(dead) depend on how many players our tracker sees (Metrica always
has 22)? Check on frames that are surely alive (ball visible and travelling 8-40 m/s) and by
visible-player bins; then a Metrica test with players randomly dropped like our tracker does.
    uv run python scripts/explore/exp020d_confound.py
"""
from exp020_hmm3 import *  # noqa: F403
from metrica_lib import load_game, PITCH  # noqa: E402
from deadlib import dead_features  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

nvis = np.isfinite(ctx.tr.xy[..., 0]).sum(1)
bmm = np.where(np.isfinite(bm), bm, np.nan)
bspd = pd.Series(np.hypot(*np.gradient(bmm, axis=0).T) * FPS).rolling(5, center=True, min_periods=1).median().values
alive_sure = ctx.play & ctx.bv & (bspd > 8) & (bspd < 40)
print("our match, surely-alive frames (fast ball): mean P(dead) by visible players")
for lo_, hi_ in ((0, 16), (16, 19), (19, 21), (21, 23), (23, 99)):
    m = alive_sure & (nvis >= lo_) & (nvis < hi_)
    m2 = ctx.play & (nvis >= lo_) & (nvis < hi_)
    print(f"  {lo_:>2}-{hi_ - 1:<2} players: n {m.sum():6d}  P(dead) {np.nanmean(p_dead[m]):.3f}   | all play frames: share {m2.mean() / ctx.play.mean():.3f} P(dead) {np.nanmean(p_dead[m2]):.3f}")
print(f"  ball visibility vs visible players (play): corr {np.corrcoef(ctx.bv[ctx.play], nvis[ctx.play])[0, 1]:.2f}")

# Metrica with our tracker's player dropout pattern: copy our per-frame missing-slot pattern
print("\nMetrica LOGO with players dropped (each frame keeps the number of players our tracker sees in a random frame-block)")
rng = np.random.default_rng(0)
games = {g: load_game(g) for g in (1, 2, 3)}
play_idx = np.flatnonzero(ctx.play)


def degrade(g):
    xy = g.xy.copy()
    n = len(xy)
    # contiguous blocks of 10 s take the visible count of a random 10 s block of our match
    for s in range(0, n, 250):
        k = int(nvis[rng.choice(play_idx)])
        on = np.flatnonzero(np.isfinite(xy[s, :, 0]))
        drop = rng.choice(on, size=max(len(on) - k, 0), replace=False) if len(on) > k else []
        xy[s:s + 250, drop] = np.nan
    return xy


Fc, Fd = {}, {}
for gid, g in games.items():
    Fc[gid] = np.load(os.path.join(OUT, "metrica", f"feat_game{gid}.npz"))["X"]
    Fd[gid] = dead_features(degrade(g), g.team, PITCH).values.astype(np.float32)
for gid, g in games.items():
    pl = g.period > 0
    trn = [k for k in games if k != gid]
    for name, Ftr in (("train clean", Fc), ("train degraded", Fd)):
        X = np.concatenate([Ftr[k][games[k].period > 0][::5] for k in trn])
        y = np.concatenate([games[k].dead[games[k].period > 0][::5] for k in trn])
        clf = HistGradientBoostingClassifier(max_iter=300, random_state=0).fit(X, y)
        a_c = roc_auc_score(g.dead[pl], clf.predict_proba(Fc[gid][pl])[:, 1])
        pdg = clf.predict_proba(Fd[gid][pl])[:, 1]
        a_d = roc_auc_score(g.dead[pl], pdg)
        print(f"  game {gid} {name:<15}: AUC on clean {a_c:.3f} | on degraded {a_d:.3f}, mean P(dead) degraded "
              f"{pdg.mean():.3f} vs true share {g.dead[pl].mean():.3f}")
