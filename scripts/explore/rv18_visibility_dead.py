"""RV18: ball (in)visibility as evidence of dead ball, trained and judged on Metrica.

In both Metrica (88% of ball-less play frames are dead, exp-042) and BAR-ATH (84% of gap frames
decoded D, exp-040) the ball tracking is lost mostly while the ball is dead. So "where and when the ball
disappears / reappears" is evidence of the stoppage and of its edges. Metrica has human stoppages, so
it can judge this (validator B of the RV protocol).

Models (leave-one-match-out GBM, every 5th play frame, the exp-019 recipe):
  players   the exp-019/021 player-only features (deadlib.dead_features) = current v4 P(dead);
  +vis      players + visibility features: visible now, time since the ball was lost / until it
            reappears (offline, both directions, capped 60 s), length of the current gap, and where the
            ball was last seen / is first seen again (distance to touchline / goal line, outside the
            pitch, speed at loss).
Judged on Metrica with the NATIVE ball (the mask whose gaps are aligned with dead time, like BAR-ATH):
frame AUC, stoppage episodes (hmm3.dead_only + episode_scores: P/R/F1 at IoU 0.5, edge errors) and the
whole v4 decoder (ball+free, labels base and mid, temperature 0.85) spellF1 vs the event and `cross` GTs.
    OMP_NUM_THREADS=4 uv run python scripts/explore/rv18_visibility_dead.py
"""
import os
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

import featlib
import rvlib  # noqa: F401  (puts scripts/ on sys.path)
import make_submission as ms
from deadlib import dead_features
from exp026_v5 import FPS, GIDS
from hmm3 import dead_only, episode_scores
from metrica_lib import PITCH, load_game
from rv19_metrica_decoder import bench, decode, score

OUT = os.path.join(featlib.OUT, "rv18")
os.makedirs(OUT, exist_ok=True)
STEP = 5
CAP = 60.0
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:6.1f}s] {msg}", flush=True)


def visibility_features(vis, ball_xy, pitch=PITCH):
    """Per-frame features of the ball-visibility pattern (no ball position needed inside the gaps)."""
    n = len(vis)
    idx = np.arange(n)
    last_vis = np.maximum.accumulate(np.where(vis, idx, -1))
    next_vis = np.minimum.accumulate(np.where(vis, idx, n)[::-1])[::-1]
    # loss / reappearance edges around the current frame
    lost = np.r_[False, vis[:-1] & ~vis[1:]]           # first invisible frame of a gap
    back = np.r_[False, ~vis[:-1] & vis[1:]]           # first visible frame after a gap
    last_loss = np.maximum.accumulate(np.where(lost, idx, -1))
    next_back = np.minimum.accumulate(np.where(back, idx, n)[::-1])[::-1]
    t_since = np.where(vis, 0, np.minimum((idx - last_loss) / FPS, CAP))
    t_until = np.where(vis, 0, np.minimum((next_back - idx) / FPS, CAP))
    gap_len = np.minimum(t_since + t_until, 2 * CAP)
    # visible side: time since the ball came back / until it is lost next
    last_back = np.maximum.accumulate(np.where(back, idx, -1))
    next_loss = np.minimum.accumulate(np.where(lost, idx, n)[::-1])[::-1]
    t_since_back = np.where(vis, np.minimum((idx - np.maximum(last_back, 0)) / FPS, CAP), 0)
    t_until_loss = np.where(vis, np.minimum((next_loss - idx) / FPS, CAP), 0)
    L, W = float(pitch[0]), float(pitch[1])

    def at(j):
        j = np.clip(j, 0, n - 1)
        b = ball_xy[j]
        x, y = b[:, 0], b[:, 1]
        return (np.minimum(y, W - y), np.minimum(x, L - x),
                ((x < -1) | (x > L + 1) | (y < -1) | (y > W + 1)).astype(np.float32))

    sl_t, sl_g, sl_o = at(last_vis)   # where it was last seen
    fs_t, fs_g, fs_o = at(next_vis)   # where it is first seen again
    bx = pd.Series(ball_xy[:, 0]).ffill().bfill().values
    by = pd.Series(ball_xy[:, 1]).ffill().bfill().values
    sp = pd.Series(np.hypot(np.gradient(bx), np.gradient(by)) * FPS).rolling(FPS // 2, min_periods=1).mean().values
    sp_loss = sp[np.clip(last_vis, 0, n - 1)]
    F = np.column_stack([vis.astype(np.float32), t_since, t_until, gap_len, t_since_back, t_until_loss,
                         sl_t, sl_g, sl_o, fs_t, fs_g, fs_o, np.minimum(sp_loss, 40)])
    return np.nan_to_num(F, nan=-1).astype(np.float32)


def main():
    B = bench()
    feats, ys, plays = {}, {}, {}
    for gid in GIDS:
        g = load_game(gid)
        native = np.isfinite(g.ball[:, 0])
        Fp = dead_features(g.xy, g.team, PITCH).values.astype(np.float32)
        Fv = visibility_features(native, g.ball)
        feats[gid] = {"players": Fp, "+vis": np.concatenate([Fp, Fv], 1), "vis only": Fv}
        ys[gid] = g.dead
        plays[gid] = B[gid]["play"]
        log(f"game {gid}: features {Fp.shape[1]} + {Fv.shape[1]}")
    rows = []
    for gid in GIDS:
        others = [o for o in GIDS if o != gid]
        G = B[gid]
        play = plays[gid]
        for name in ("players", "+vis", "vis only"):
            X = np.concatenate([feats[o][name][plays[o]][::STEP] for o in others])
            y = np.concatenate([ys[o][plays[o]][::STEP] for o in others])
            clf = HistGradientBoostingClassifier(max_iter=300, random_state=0).fit(X, y)
            p = clf.predict_proba(feats[gid][name])[:, 1].astype(np.float32)
            auc = roc_auc_score(ys[gid][play], p[play])
            dd = np.zeros(len(p), bool)
            for a, b in G["periods"]:
                dd[a:b] = dead_only(p[a:b], ms.PRIOR_D, temp_d=ms.D_PARAMS["temp_d"], min_dead_s=ms.D_PARAMS["min_dead_s"],
                                    stops_per_min=ms.D_PARAMS["stops_per_min"], mean_dead_s=ms.D_PARAMS["mean_dead_s"],
                                    bias=ms.D_PARAMS["bias"])
            ep = episode_scores(ys[gid].astype(bool), dd, valid=play)
            G2 = dict(G, p_dead=p)
            for mode in ("base", "mid"):
                sc = score(G2, decode(G2, mode, G["masks"]["native"]))
                rows.append(dict(game=gid, model=name, mode=mode, auc=auc, ep_p=ep["prec"], ep_r=ep["rec"], ep_f1=ep["f1"],
                                 start_err=ep["start_err"], end_err=ep["end_err"], event=sc["event"], cross=sc["cross"],
                                 rate=sc["rate"], ev_blocks=sc["event_blocks"], cr_blocks=sc["cross_blocks"]))
            log(f"game {gid} {name}: AUC {auc:.3f} stoppage F1 {ep['f1']:.2f} edges {ep['start_err']:.1f}/{ep['end_err']:.1f} s")
    df = pd.DataFrame(rows)
    df.to_pickle(os.path.join(OUT, "results.pkl"))
    print(df.groupby(["mode", "model"])[["auc", "ep_p", "ep_r", "ep_f1", "start_err", "end_err", "event", "cross", "rate"]]
          .mean().round(3).to_string())
    for mode in ("base", "mid"):
        for name in ("+vis", "vis only"):
            a = df[(df["mode"] == mode) & (df.model == name)].set_index("game")
            r = df[(df["mode"] == mode) & (df.model == "players")].set_index("game")
            for gk, bk in (("event", "ev_blocks"), ("cross", "cr_blocks")):
                d = a[gk] - r[gk]
                bd = np.concatenate([np.array(x) - np.array(y) for x, y in zip(a[bk], r[bk])])
                print(f"{mode} {name} vs players, {gk}: Δ {d.mean():+.4f}  games {(d > 0).sum()}/{(d < 0).sum()}  "
                      f"blocks {(bd > 1e-9).sum()}/{(bd < -1e-9).sum()}")


if __name__ == "__main__":
    main()
