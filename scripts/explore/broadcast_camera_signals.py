"""Aggregate check of the broadcast camera as a sensor (no video needed).

Maps the broadcast homography onto the tactical timeline (exp-034 offsets) and measures:
  - aim: pitch point under the image centre vs the tactical ball (and the same for the tactical camera);
  - lag of the aim behind the ball;
  - zoom (metres per 100 px at the image centre) and camera cuts by v4 state (D vs live).
Prints aggregate stats only. Run from the repo root.
"""
import json
import numpy as np
import pandas as pd

from mtah_2027 import atd

HALVES = [(11185, 90652), (110808, 190198)]
P = np.array([105.3, 68.0])
CENTRE = np.array([960.0, 540.0])
FPS = 25


def load_h(path, n):
    df = pd.read_csv(path)
    H = np.full((n, 3, 3), np.nan)
    ok = df.valid.values.astype(bool)
    H[df.frame.values[ok]] = df[[f"h{i}{j}" for i in range(3) for j in range(3)]].values[ok].reshape(-1, 3, 3)
    return H


def pix_to_pitch(H, px):
    """Pixel -> pitch metres for every frame (NaN where H is missing)."""
    out = np.full((len(H), 2), np.nan)
    ok = np.isfinite(H[:, 0, 0])
    Hi = np.linalg.inv(H[ok])
    v = Hi @ np.r_[px, 1.0]
    out[ok] = v[:, :2] / v[:, 2:3] * P
    return out


off = json.load(open("out/explore/exp034/offsets.json"))
tt = atd.load("tactical")
n = tt.n_frames
ball = tt.balon * P
bvis = tt.balon_visible

sub = pd.read_csv("out/submission/submission_v4.csv")
lab = np.full(n, "?", object)
lab[sub.frame.values] = sub.label.values
isD, live = lab == "D", np.isin(lab, ["H", "A"])

Ht = load_h("data/tactical/tactical/BAR-ATH_tactical_homography.csv", n)
nb = int(pd.read_csv("data/broadcast/broadcast/BAR-ATH_broadcast_homography.csv", usecols=["frame"]).frame.max()) + 1
Hb_raw = load_h("data/broadcast/broadcast/BAR-ATH_broadcast_homography.csv", nb)
Hb = np.full((n, 3, 3), np.nan)
for (lo, hi), o in zip(HALVES, [off["offset_1h"], off["offset_2h"]]):
    b = np.arange(lo, hi) - o
    k = (b >= 0) & (b < nb)
    Hb[np.arange(lo, hi)[k]] = Hb_raw[b[k]]

graded = np.zeros(n, bool)
for lo, hi in HALVES:
    graded[lo:hi] = True

res = {}
for name, H in [("tactical", Ht), ("broadcast", Hb)]:
    aim = pix_to_pitch(H, CENTRE)
    aim2 = pix_to_pitch(H, CENTRE + [100, 0])
    zoom = np.hypot(*(aim2 - aim).T)  # metres per 100 px
    inpitch = np.isfinite(aim[:, 0]) & (aim[:, 0] > -20) & (aim[:, 0] < 125) & (aim[:, 1] > -20) & (aim[:, 1] < 88)
    m = graded & bvis & inpitch & live
    err = np.hypot(*(aim[m] - ball[m]).T)
    r = [np.corrcoef(aim[m, i], ball[m, i])[0, 1] for i in range(2)]
    print(f"\n[{name}] aim usable on {inpitch[graded].mean():.1%} of graded frames")
    print(f"  aim vs ball (live, ball visible, n={m.sum()}): r_x={r[0]:.2f} r_y={r[1]:.2f}; |err| p50={np.median(err):.1f} m p90={np.percentile(err, 90):.1f} m")
    # linear calibration aim -> ball, fitted on the 1st half and tested on the 2nd (provider ball as target)
    X = np.c_[aim, np.ones(n)]
    tr, te = m & (np.arange(n) < HALVES[0][1]), m & (np.arange(n) >= HALVES[1][0])
    W = np.linalg.lstsq(X[tr], ball[tr], rcond=None)[0]
    ec = np.hypot(*(X[te] @ W - ball[te]).T)
    print(f"  calibrated aim (fit 1st half, test 2nd): |err| p50={np.median(ec):.1f} m p90={np.percentile(ec, 90):.1f} m; < 10 m: {(ec < 10).mean():.0%}")
    # lag: aim at t+L vs ball at t
    best = []
    for L in range(-50, 51, 5):
        a = np.roll(aim[:, 0], -L)
        mm = m & np.roll(m, -L)
        best.append((np.median(np.abs(a[mm] - ball[mm, 0])), L))
    e0 = [e for e, L in best if L == 0][0]
    eb, Lb = min(best)
    print(f"  best lag (aim behind ball): {Lb / FPS:+.1f} s, median |dx| {eb:.1f} m (lag 0: {e0:.1f} m)")
    zl, zd = np.nanmedian(zoom[graded & live & inpitch]), np.nanmedian(zoom[graded & isD & inpitch])
    print(f"  zoom m/100px: live {zl:.1f}, D {zd:.1f}")
    # live gaps without ball: is there an aim?
    g = graded & live & ~bvis
    print(f"  live frames without ball (v4): {g.sum()}, aim usable on {inpitch[g].mean():.1%}")
    res[name] = (aim, inpitch)

# Broadcast cuts between valid shots: aim jumps > 10 m in one frame
aim, ok = res["broadcast"]
jump = np.r_[False, np.hypot(*np.diff(aim, axis=0).T) > 10] & ok & np.r_[False, ok[:-1]]
inv_on = np.r_[False, ~ok[1:] & ok[:-1]] & graded
mins_live, mins_D = (graded & live).sum() / FPS / 60, (graded & isD).sum() / FPS / 60
print(f"\n[broadcast] cuts between valid shots (aim jump > 10 m): {jump[graded].sum()}; per min live {jump[graded & live].sum() / mins_live:.2f}, per min D {jump[graded & isD].sum() / mins_D:.2f}")
print(f"[broadcast] cuts to no-homography: per min live {inv_on[live].sum() / mins_live:.2f}, per min D {inv_on[isD].sum() / mins_D:.2f}")
# Combined aim error when tactical ball missing in live play: broadcast aim vs tactical aim disagreement
both = graded & live & ~bvis & res["broadcast"][1] & res["tactical"][1]
print(f"[both] live no-ball frames with both aims: {both.sum()}, |broadcast aim - tactical aim| p50 {np.median(np.hypot(*(res['broadcast'][0][both] - res['tactical'][0][both]).T)):.1f} m")
