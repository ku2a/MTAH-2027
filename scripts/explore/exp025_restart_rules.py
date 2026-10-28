"""exp-025 (D-T9), step 1: which team restarts after a stoppage? Rules vs a no-GT reference.
For every stoppage decoded by v3 (submission_v3.csv), outside the public window +-1 min:
  reference  team of the first stable control (< 1.5 m for >= 12 frames, ball visible) after the
             stoppage ends (up to 10 s later) -- who actually played the restart, by the tracking
  v3         v3 label on the first frame after the stoppage
  pfree      P_free over the last second of the stoppage (shape of the teams)
  location   where the ball is when play resumes (visible ball in the 2 s before the end, else the
             camera+players estimate of exp-024): goal area -> goal kick by the team defending that
             goal; corner -> the attacking team; elsewhere abstain
  lasttouch  ball visibly leaves the pitch around the start of the stoppage: the team of the last
             player within 2 m of the ball before it left; the other team restarts
Writes the per-stoppage evidence to out/explore/exp025_restart.npz. Aggregates only.
    uv run python scripts/explore/exp025_restart_rules.py
"""
import os

import numpy as np
import pandas as pd

import featlib
from common import LO, HI, OUT, ROOT, pm
from mtah_2027 import atd

FPS = 25
H, A, D = 0, 1, 2
L, W = float(atd.CAMPO[0]), float(atd.CAMPO[1])
GOAL_DX, GOAL_DY, CORNER_DX, CORNER_DY = 12.0, 14.0, 10.0, 22.0   # zones (m), generous: estimate error ~8 m
TOUCH_DIST, OUT_MARGIN = 2.0, 1.0


def stable_control(lab):
    """(N,) team of the player in stable control (< CTRL_DIST for >= CTRL_FRAMES), else -1."""
    close = np.where((lab["dmin"] < featlib.CTRL_DIST) & (lab["near_team"] >= 0), lab["near_team"], -1)
    s = pd.Series(close)
    run = s.groupby(s.ne(s.shift()).cumsum()).cumcount().values + 1
    return np.where((close >= 0) & (run >= featlib.CTRL_FRAMES), close, -1)


def episodes(mask):
    d = np.diff(np.r_[0, mask.astype(np.int8), 0])
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def restart_evidence(tr, lab, pred, sign, cam, pub=None):
    """Per decoded stoppage [s, e): dict of rule outputs (team or -1) and the reference."""
    ball = tr.metros(tr.balon)
    vis = lab["ball"]
    stab = stable_control(lab)
    n = len(pred)
    with np.errstate(invalid="ignore"):
        out = vis & ((ball[:, 0] < -OUT_MARGIN) | (ball[:, 0] > L + OUT_MARGIN)
                     | (ball[:, 1] < -OUT_MARGIN) | (ball[:, 1] > W + OUT_MARGIN))
    rows = []
    for s, e in episodes(pred == D):
        if e >= n or s < 5 * FPS or (pub is not None and pub[s:e + 10 * FPS].any()) or sign[e] == 0:
            continue
        r = dict(s=s, e=e)
        # reference: first stable control after the end, ball visible
        w = np.where((stab[e:e + 10 * FPS] >= 0) & vis[e:e + 10 * FPS])[0]
        r["ref"] = stab[e + w[0]] if len(w) else -1
        r["ref_delay"] = w[0] / FPS if len(w) else np.nan
        r["v3"] = pred[e]
        # location of the restart
        wv = np.arange(max(s, e - 2 * FPS), e)
        wv = wv[vis[wv]]
        if len(wv):
            p, src = np.median(ball[wv], 0), "ball"
        else:
            wc = np.arange(e - FPS, min(e + FPS, n))
            p, src = np.array([np.nanmedian(cam["est_x"][wc]), np.nanmedian(cam["est_y"][wc])]), "camera"
        r["loc_src"] = src
        loc = -1
        if np.all(np.isfinite(p)):
            near0 = p[0] < L / 2
            dx = p[0] if near0 else L - p[0]
            # team defending the goal at x=0: H if H attacks +x (sign=+1)
            owner = (H if sign[e] > 0 else A) if near0 else (A if sign[e] > 0 else H)
            if dx < GOAL_DX and abs(p[1] - W / 2) < GOAL_DY:
                loc = owner                       # goal kick
            elif dx < CORNER_DX and abs(p[1] - W / 2) > CORNER_DY:
                loc = 1 - owner                   # corner kick
        r["location"] = loc
        # last touch before the ball left the pitch (around the start of the stoppage)
        lt = -1
        wo = np.where(out[s - 3 * FPS:s + 2 * FPS])[0]
        if len(wo):
            f = s - 3 * FPS + wo[0]               # first frame seen out
            back = np.arange(max(f - 3 * FPS, 0), f)
            touch = back[(lab["dmin"][back] < TOUCH_DIST) & (lab["near_team"][back] >= 0)]
            if len(touch):
                lt = 1 - lab["near_team"][touch[-1]]
        r["lasttouch"] = lt
        rows.append(r)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    tr = featlib.load_tracking()
    lab = featlib.labels(tr)
    pred = pm.label_codes(pm.read_label_csv(os.path.join(ROOT, "out", "submission", "submission_v3.csv")))
    sign = featlib.attack_sign(tr)
    cam = np.load(os.path.join(OUT, "camera_ball.npz"))
    pf = np.load(os.path.join(OUT, "seed_ensemble_oof.npz"))["P_free"]
    n = len(pred)
    pub = np.zeros(n, bool)
    pub[LO - 1500:HI + 1500] = True
    df = restart_evidence(tr, lab, pred, sign, cam, pub)
    df["pfree"] = [int(np.nanmean(pf[e - FPS:e]) > 0.5) for e in df.e]
    df.to_pickle(os.path.join(OUT, "exp025_restart.pkl"))
    ok = df[df.ref >= 0]
    print(f"decoded stoppages outside the window: {len(df)}; with a reference restart team: {len(ok)} "
          f"(median delay to the first stable control {ok.ref_delay.median():.1f} s)")
    print(f"{'rule':<12} {'coverage':>9} {'agree w/ ref':>13}")
    for k in ("v3", "pfree", "location", "lasttouch"):
        fired = ok[ok[k] >= 0]
        print(f"{k:<12} {len(fired) / len(ok):9.0%} {np.mean(fired[k] == fired.ref):13.0%}  (n={len(fired)})")
    for src in ("ball", "camera"):
        f = ok[(ok.location >= 0) & (ok.loc_src == src)]
        print(f"  location from {src}: n={len(f)} agree {np.mean(f.location == f.ref) if len(f) else np.nan:.0%}")
    both = ok[(ok.location >= 0) & (ok.lasttouch >= 0)]
    print(f"location and lasttouch both fire: n={len(both)}, agree with each other {np.mean(both.location == both.lasttouch):.0%}")
    comb = np.where(ok.location >= 0, ok.location, ok.lasttouch)
    f = comb >= 0
    print(f"location else lasttouch: coverage {f.mean():.0%}, agree {np.mean(comb[f] == ok.ref.values[f]):.0%}; "
          f"v3 agree on those {np.mean(ok.v3.values[f] == ok.ref.values[f]):.0%}")
    c = df[(df.s < 136717) & (df.e > 136717 - 30 * FPS)]
    print("case 136717:", c[["ref", "v3", "pfree", "location", "loc_src", "lasttouch"]].to_dict("records"),
          "stoppage ends", ((c.e - 136717) / FPS).round(1).tolist(), "s from the case frame")
