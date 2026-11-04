"""Ball-free temporal-interaction and topology team descriptors (ideas FE2, FE7, FE8, FE10).

Families saved to out/explore/features/ (see featlib.save_family):
- leadlag   (FE2): who leads / who follows. Rolling cross-correlation of the two teams' mean
                   velocities over lags -2..+2 s (centred windows of 4 s and 10 s, 5 Hz), plus a
                   per-pair version on Hungarian-matched H-A pairs. Sign convention everywhere:
                   POSITIVE lag = H leads (A's movement repeats H's movement later).
- sync      (FE8): Kuramoto order parameter of velocity headings per team and for all outfield
                   players, cluster-phase synchrony of x-velocities (Hilbert phase, 0.1-1 Hz),
                   inter-team heading alignment and phase lead.
- tda       (FE7): persistent homology (ripser, Rips, maxdim 1) of each team's outfield cloud and
                   of all visible players, 5 Hz; plus 2 s rolling means.
- multiscale(FE10): rolling mean/std/trend, past-only and future-only, of a few core signals.

Conventions fixed a priori (nothing tuned on the public window):
- Oriented metric coordinates (H always attacks +x). Positions outside the halves set to NaN.
- Goalkeeper proxy: per frame, the deepest visible player of each team (min x for H, max x
  for A) is dropped from the "outfield" set.
- Features are defined only where both teams have >= 7 visible players.
- 5 Hz computations sample frame 5*s (velocities pre-smoothed with a centred 5-frame mean);
  upsampled to 25 Hz by linear interpolation (NaN if a neighbour is NaN).

Only aggregates are printed. Run from the repo root:
    uv run python scripts/explore/fe_temporal.py
"""
import time

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.signal import butter, filtfilt, hilbert
from scipy.spatial import ConvexHull

from featlib import *  # noqa: F401,F403

T0 = time.time()
SUB = 5            # 25 Hz -> 5 Hz
MIN_VIS = 7
MOVE_SPEED = 1.0   # m/s, Kuramoto only over moving players
LAGS = 10          # 5 Hz samples = 2 s


def tick(msg):
    print(f"[{time.time() - T0:6.1f}s] {msg}", flush=True)


# ---------------------------------------------------------------------------------- helpers
def roll_sum(x, w, mode):
    """Rolling sum along axis 0 (NaN must already be zeroed). mode: center | past | future."""
    T = x.shape[0]
    c = np.concatenate([np.zeros((1,) + x.shape[1:]), np.cumsum(x, 0, dtype=np.float64)])
    i = np.arange(T)
    if mode == "center":
        lo = i - w // 2
        hi = lo + w
    elif mode == "past":
        hi = i + 1
        lo = hi - w
    else:
        lo = i
        hi = i + w
    lo = np.clip(lo, 0, T)
    hi = np.clip(hi, 0, T)
    return c[hi] - c[lo]


def roll_stats(x, w, mode, min_frac=0.5, stats=("mean",)):
    """NaN-aware rolling mean / std / linear trend (per second) of a 1-D series."""
    ok = np.isfinite(x)
    x0 = np.where(ok, x, 0.0).astype(np.float64)
    n = roll_sum(ok.astype(np.float64), w, mode)
    sx = roll_sum(x0, w, mode)
    good = n >= max(2, min_frac * w)
    out = {}
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = sx / n
        if "mean" in stats:
            out["mean"] = np.where(good, mean, np.nan)
        if "std" in stats:
            sxx = roll_sum(x0 * x0, w, mode)
            var = np.maximum(sxx / n - mean ** 2, 0)
            out["std"] = np.where(good, np.sqrt(var), np.nan)
        if "trend" in stats:
            t = np.arange(len(x), dtype=np.float64) / FPS
            t0 = np.where(ok, t, 0.0)
            st = roll_sum(t0, w, mode)
            stt = roll_sum(t0 * t0, w, mode)
            stx = roll_sum(t0 * x0, w, mode)
            den = n * stt - st * st
            out["trend"] = np.where(good & (den > 0), (n * stx - st * sx) / den, np.nan)
    return out


def smooth5(a):
    """Centred 5-frame NaN-aware mean along axis 0 (anti-alias before 5 Hz sampling)."""
    flat = a.reshape(a.shape[0], -1)
    out = pd.DataFrame(flat).rolling(SUB, center=True, min_periods=3).mean().to_numpy(np.float32)
    return out.reshape(a.shape)


def up(xs, n):
    """5 Hz samples (sample s = frame 5s) -> 25 Hz by linear interpolation."""
    f = np.arange(n)
    s0 = f // SUB
    s1 = np.minimum(s0 + 1, len(xs) - 1)
    w = (f % SUB) / SUB
    if xs.ndim == 2:
        w = w[:, None]
    a, b = xs[s0], xs[s1]
    return np.where(w == 0, a, a * (1 - w) + b * w).astype(np.float32)


def corr_lags(VH, VA, W, L, min_frac=0.8):
    """Pearson correlation (combined over the last axis d) of VH[t] with VA[t+l], l=-L..L.

    VH: (C, W, P, d) windows; VA: (C, W+2L, P, d). Returns (C, P, 2L+1).
    """
    C, _, P, _ = VH.shape
    out = np.full((C, P, 2 * L + 1), np.nan, np.float32)
    okh = np.isfinite(VH[..., 0])
    for j in range(2 * L + 1):
        B = VA[:, j:j + W]
        m = okh & np.isfinite(B[..., 0])
        n = m.sum(1)
        a = np.where(m[..., None], VH, 0.0)
        b = np.where(m[..., None], B, 0.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            sa, sb = a.sum(1), b.sum(1)
            nn = np.maximum(n, 1)[..., None]
            cov = ((a * b).sum(1) - sa * sb / nn).sum(-1)
            va = ((a * a).sum(1) - sa * sa / nn).sum(-1)
            vb = ((b * b).sum(1) - sb * sb / nn).sum(-1)
            r = cov / np.sqrt(va * vb)
        out[:, :, j] = np.where((n >= min_frac * W) & (va > 1e-6) & (vb > 1e-6), r, np.nan)
    return out


def lag_summary(cr, L):
    """From (..., 2L+1) correlations: optimal signed lag (s), peak corr, asymmetry, soft lag."""
    allnan = ~np.isfinite(cr).any(-1)
    crf = np.where(np.isfinite(cr), cr, -np.inf)
    j = np.argmax(crf, -1)
    lag = (j - L).astype(np.float32) / (FPS / SUB)
    peak = np.max(crf, -1)
    asym = np.nanmean(cr[..., L + 1:], -1) - np.nanmean(cr[..., :L], -1)
    pos = np.clip(np.nan_to_num(cr, nan=0.0), 0, None)
    lags_s = (np.arange(2 * L + 1) - L) / (FPS / SUB)
    with np.errstate(invalid="ignore", divide="ignore"):
        soft = (pos * lags_s).sum(-1) / pos.sum(-1)
    for a in (lag, peak, asym, soft):
        a[allnan] = np.nan
    peak = np.where(np.isfinite(peak), peak, np.nan)
    return lag, peak, asym, soft


def windows(v5, ts, W, L, slots=None):
    """Gather centred windows from a 5 Hz array.

    v5: (T, d) or (T, S, d). Returns VH-type (C, W, P, d) and VA-type (C, W+2L, P, d) windows,
    where for (T, S, d) arrays `slots` = (IH, IA) of shape (C, P) (-1 = no slot).
    """
    T = v5.shape[0]
    offs = np.arange(-(W // 2) - L, W - W // 2 + L)
    tt = ts[:, None] + offs[None]
    oob = (tt < 0) | (tt >= T)
    tt = np.clip(tt, 0, T - 1)
    if slots is None:
        g = v5[tt][:, :, None, :]                    # (C, W+2L, 1, d)
        g[oob] = np.nan
        return g
    IH, IA = slots
    gh = v5[tt[:, L:L + W, None], np.clip(IH, 0, None)[:, None, :]]
    ga = v5[tt[:, :, None], np.clip(IA, 0, None)[:, None, :]]
    gh[np.broadcast_to((IH < 0)[:, None, :], gh.shape[:3])] = np.nan
    ga[np.broadcast_to((IA < 0)[:, None, :], ga.shape[:3])] = np.nan
    ga[oob] = np.nan
    gh[oob[:, L:L + W]] = np.nan
    return gh, ga


def report(fam, X, names, lab, top=10):
    print(f"\n=== family {fam}: {X.shape[1]} features ===")
    df = screen(X, names, lab, top=top)
    df.to_csv(os.path.join(OUT, f"fe_temporal_screen_{fam}.csv"), index=False)
    gbm_cv(X, lab)
    return df


# ---------------------------------------------------------------------------------- base data
tr = load_tracking()
lab = labels(tr)
N = tr.n_frames
sgn = attack_sign(tr)
xy = oriented_xy(tr)
xy[sgn == 0] = np.nan
team = tr.equipo
vis = np.isfinite(xy[..., 0])
isH, isA = team == H, team == A
nvisH, nvisA = vis[:, isH].sum(1), vis[:, isA].sum(1)
valid = (nvisH >= MIN_VIS) & (nvisA >= MIN_VIS)

# goalkeeper proxy -> outfield mask
x = xy[..., 0]
gkH = np.argmin(np.where(vis & isH, x, np.inf), 1)
gkA = np.argmax(np.where(vis & isA, x, -np.inf), 1)
out = vis.copy()
out[np.arange(N), gkH] = False
out[np.arange(N), gkA] = False
outH, outA = out & isH, out & isA
tick(f"loaded; valid frames {valid.mean():.3f} of all, {valid[lab['play']].mean():.3f} of play")

vel = velocities(xy)                                   # (N, S, 2) m/s
tick("velocities")


def team_mean(a, m):
    w = m[..., None] & np.isfinite(a)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.where(w, a, 0).sum(1) / w.sum(1)
    r[~valid] = np.nan
    return r.astype(np.float32)


vT = {H: team_mean(vel, outH), A: team_mean(vel, outA)}      # (N, 2) team mean velocity
cT = {H: team_mean(xy, outH), A: team_mean(xy, outA)}        # outfield centroid
spread = {}
for t, m in ((H, outH), (A, outA)):
    d = np.hypot(*(xy - cT[t][:, None, :]).transpose(2, 0, 1))
    with np.errstate(invalid="ignore", divide="ignore"):
        s = np.where(m & np.isfinite(d), d, 0).sum(1) / (m & np.isfinite(d)).sum(1)
    s[~valid] = np.nan
    spread[t] = s.astype(np.float32)

# 5 Hz arrays
v5 = smooth5(vel)[::SUB]                                # (T, S, 2)
vT5 = {t: smooth5(vT[t])[::SUB] for t in (H, A)}
xy5, out5, vis5, valid5 = xy[::SUB], out[::SUB], vis[::SUB], valid[::SUB]
T5 = len(xy5)
ts_all = np.flatnonzero(valid5)
tick(f"5 Hz samples: {T5}, valid {len(ts_all)}")

# ================================================================================ leadlag (FE2)
L = LAGS
ll_cols, ll_names = [], []
for Wsec in (4, 10):
    W = Wsec * FPS // SUB
    gH = windows(vT5[H], ts_all, W, L)[:, L:L + W]      # (C, W, 1, 2)
    gA = windows(vT5[A], ts_all, W, L)                  # (C, W+2L, 1, 2)
    for comp, sl in (("x", slice(0, 1)), ("y", slice(1, 2)), ("xy", slice(0, 2))):
        cr = corr_lags(gH[..., sl], gA[..., sl], W, L)[:, 0]   # (C, 2L+1)
        lag, peak, asym, soft = lag_summary(cr, L)
        feats = dict(lag=lag, peak=peak, asym=asym, r0=cr[:, L])
        if comp == "xy":
            feats["softlag"] = soft
        for k, v in feats.items():
            col = np.full(T5, np.nan, np.float32)
            col[ts_all] = v
            ll_cols.append(col)
            ll_names.append(f"cc_{comp}_w{Wsec}_{k}")
tick("centroid lead-lag")

# per-pair version: Hungarian matching of outfield H-A players at each 5 Hz sample (positions)
P = 11
IH = np.full((T5, P), -1, np.int32)
IA = np.full((T5, P), -1, np.int32)
sH, sA = np.flatnonzero(isH), np.flatnonzero(isA)
for t in ts_all:
    h = sH[out5[t, sH]]
    a = sA[out5[t, sA]]
    if len(h) < 5 or len(a) < 5:
        continue
    D = np.linalg.norm(xy5[t, h][:, None] - xy5[t, a][None], axis=-1)
    r, c = linear_sum_assignment(D)
    k = min(P, len(r))
    IH[t, :k], IA[t, :k] = h[r[:k]], a[c[:k]]
tick("Hungarian pairs")

W = 4 * FPS // SUB
pair_feats = {k: np.full(T5, np.nan, np.float32) for k in ("lag", "asym", "peak", "hleads", "wlag")}
for c0 in range(0, len(ts_all), 4000):
    ts = ts_all[c0:c0 + 4000]
    gh, ga = windows(v5, ts, W, L, slots=(IH[ts], IA[ts]))
    cr = corr_lags(gh, ga, W, L)                        # (C, P, 2L+1)
    lag, peak, asym, _ = lag_summary(cr, L)
    okp = np.isfinite(lag)
    npair = okp.sum(1)
    good = npair >= 5
    with np.errstate(invalid="ignore", divide="ignore"):
        pp = np.clip(np.nan_to_num(peak), 0, None) * okp
        vals = dict(lag=np.nanmean(lag, 1), asym=np.nanmean(asym, 1), peak=np.nanmean(peak, 1),
                    hleads=(np.nansum(np.sign(lag), 1)) / npair,
                    wlag=(pp * np.nan_to_num(lag)).sum(1) / pp.sum(1))
    for k, v in vals.items():
        pair_feats[k][ts] = np.where(good, v, np.nan)
for k, v in pair_feats.items():
    ll_cols.append(v)
    ll_names.append(f"pair_w4_{k}")
tick("pair lead-lag")

LL = up(np.stack(ll_cols, 1), N)
LL[~valid] = np.nan
# 10 s centred rolling means of the per-pair features (noisy at 4 s)
extra, extra_names = [], []
for j, nm in enumerate(ll_names):
    if nm.startswith("pair_"):
        extra.append(roll_stats(LL[:, j], 10 * FPS, "center")["mean"])
        extra_names.append(nm + "_rm10")
LL = np.concatenate([LL, np.stack(extra, 1).astype(np.float32)], 1)
ll_names = ll_names + extra_names
LL[~valid] = np.nan
save_family("leadlag", LL, ll_names)
df_ll = report("leadlag", LL, ll_names, lab)
# sign check: mean of the main lag features by pseudo-label (aggregate)
y = lab["team"]
m = lab["train"]
for nm in ("cc_xy_w10_lag", "cc_xy_w10_softlag", "cc_x_w10_asym", "pair_w4_lag_rm10", "pair_w4_hleads_rm10"):
    j = ll_names.index(nm)
    print(f"  sign check {nm}: mean when H poss {np.nanmean(LL[m & (y == H), j]):+.3f}, "
          f"when A poss {np.nanmean(LL[m & (y == A), j]):+.3f}  (positive = H leads)")
tick("leadlag done")

# ================================================================================ sync (FE8)
sync_cols, sync_names = [], []


def kuramoto(mask):
    sp = np.hypot(vel[..., 0], vel[..., 1])
    mv = mask & np.isfinite(sp) & (sp > MOVE_SPEED)
    with np.errstate(invalid="ignore", divide="ignore"):
        u = vel / sp[..., None]
    u = np.where(mv[..., None], u, 0)
    n = mv.sum(1)
    R = np.hypot(*u.sum(1).T) / np.maximum(n, 1)
    R = np.where((n >= 3) & valid, R, np.nan).astype(np.float32)
    return R, (n / np.maximum(mask.sum(1), 1)).astype(np.float32)


RH, fmH = kuramoto(outH)
RA, fmA = kuramoto(outA)
Rall, _ = kuramoto(out)
base = dict(kur_H=RH, kur_A=RA, kur_diff=RH - RA, kur_all=Rall)
for k, v in base.items():
    sync_cols.append(v)
    sync_names.append(k)
for k in ("kur_H", "kur_A", "kur_diff"):
    for wsec in (2, 4):
        st = roll_stats(base[k], wsec * FPS, "center", stats=("mean", "std"))
        sync_cols += [st["mean"], st["std"]]
        sync_names += [f"{k}_rm{wsec}", f"{k}_rs{wsec}"]
# inter-team heading alignment of the team mean velocities (only when both move > 0.5 m/s)
spH, spA = np.hypot(*vT[H].T), np.hypot(*vT[A].T)
with np.errstate(invalid="ignore", divide="ignore"):
    cos_head = (vT[H] * vT[A]).sum(1) / (spH * spA)
cos_head = np.where((spH > 0.5) & (spA > 0.5), cos_head, np.nan).astype(np.float32)
sync_cols += [cos_head, roll_stats(cos_head, 4 * FPS, "center")["mean"]]
sync_names += ["head_cos_HA", "head_cos_HA_rm4"]

# cluster-phase synchrony of x-velocities (Hilbert phase, band 0.1-1 Hz, runs >= 5 s)
bb, ba = butter(2, [0.1, 1.0], btype="band", fs=FPS)


def hilbert_phase(series, min_len=5 * FPS):
    ph = np.full(series.shape, np.nan, np.float32)
    ok = np.isfinite(series)
    e = np.diff(np.concatenate(([0], ok.astype(np.int8), [0])))
    for s, t in zip(np.flatnonzero(e == 1), np.flatnonzero(e == -1)):
        if t - s >= min_len:
            ph[s:t] = np.angle(hilbert(filtfilt(bb, ba, series[s:t])))
    return ph


phase = np.stack([hilbert_phase(vel[:, j, 0]) for j in range(tr.n_slots)], 1)   # (N, S)
tick("Hilbert phases")


def cluster(mask):
    m = mask & np.isfinite(phase)
    z = np.where(m, np.exp(1j * np.nan_to_num(phase)), 0).sum(1)
    n = m.sum(1)
    rho = np.where((n >= 5) & valid, np.abs(z) / np.maximum(n, 1), np.nan)
    Phi = np.where((n >= 5) & valid, np.angle(z), np.nan)
    return rho.astype(np.float32), Phi


rhoH, PhiH = cluster(outH)
rhoA, PhiA = cluster(outA)
rhoAll, _ = cluster(out)
dphi = PhiH - PhiA
cph = dict(cphase_rho_H=rhoH, cphase_rho_A=rhoA, cphase_rho_diff=rhoH - rhoA, cphase_rho_all=rhoAll,
           cphase_sin_HA=np.sin(dphi).astype(np.float32), cphase_cos_HA=np.cos(dphi).astype(np.float32))
# phase lead of the team mean x-velocities (sin > 0: H ahead in phase = H leads)
pcH, pcA = hilbert_phase(vT[H][:, 0]), hilbert_phase(vT[A][:, 0])
cph["cent_phase_sin_HA"] = np.sin(pcH - pcA).astype(np.float32)
for k, v in cph.items():
    sync_cols.append(v)
    sync_names.append(k)
    sync_cols.append(roll_stats(v, 4 * FPS, "center")["mean"].astype(np.float32))
    sync_names.append(k + "_rm4")
SY = np.stack(sync_cols, 1).astype(np.float32)
SY[~valid] = np.nan
save_family("sync", SY, sync_names)
df_sy = report("sync", SY, sync_names, lab)
tick("sync done")

# ================================================================================ tda (FE7)
from ripser import ripser  # noqa: E402


def ph_feats(pts):
    if len(pts) < 4:
        return [np.nan] * 7
    dg = ripser(pts.astype(np.float64), maxdim=1)["dgms"]
    d0 = dg[0][:, 1]
    d0 = d0[np.isfinite(d0)]
    l1 = dg[1][:, 1] - dg[1][:, 0] if len(dg[1]) else np.zeros(0)
    return [d0.sum(), d0.max(), (d0 > 5).sum(), (d0 > 10).sum(),
            l1.sum(), l1.max() if len(l1) else 0.0, (l1 > 2).sum()]


tda_base = ["h0_total", "h0_maxdeath", "h0_n5", "h0_n10", "h1_total", "h1_maxlife", "h1_n2"]
TD5 = np.full((T5, 21), np.nan, np.float32)
HULL5 = np.full((T5, 2), np.nan, np.float32)
for t in ts_all:
    ph_h = xy5[t, out5[t] & isH]
    ph_a = xy5[t, out5[t] & isA]
    ph_all = xy5[t, vis5[t]]
    TD5[t] = ph_feats(ph_h) + ph_feats(ph_a) + ph_feats(ph_all)
    for j, p in enumerate((ph_h, ph_a)):
        try:
            HULL5[t, j] = ConvexHull(p).volume
        except Exception:
            pass
tick("ripser")
tda_names = [f"{g}_{b}" for g in ("H", "A", "all") for b in tda_base]
TD = up(TD5, N)
hull = up(HULL5, N)
TD = np.concatenate([TD, (TD[:, [0]] - TD[:, [7]]), (TD[:, [4]] - TD[:, [11]])], 1)
tda_names += ["diff_h0_total", "diff_h1_total"]
rm = np.stack([roll_stats(TD[:, j], 2 * FPS, "center")["mean"] for j in range(TD.shape[1])], 1)
TDA = np.concatenate([TD, rm.astype(np.float32)], 1)
tda_names = tda_names + [n + "_rm2" for n in tda_names]
TDA[~valid] = np.nan
hull[~valid] = np.nan
save_family("tda", TDA, tda_names)
df_td = report("tda", TDA, tda_names, lab)

# does TDA add anything beyond spread / hull area?
BASE = np.stack([spread[H], spread[A], hull[:, 0], hull[:, 1]], 1)
base_names = ["spread_H", "spread_A", "hull_H", "hull_A"]
m = lab["train"] & np.isfinite(BASE).all(1)
print("\nTDA vs simple baselines (train frames): max |Pearson| / |Spearman| with spread/hull per team")
rows = []
for j, nm in enumerate(tda_names[:23]):
    v = TDA[m, j]
    ok = np.isfinite(v)
    pr = [abs(np.corrcoef(v[ok], BASE[m][ok, k])[0, 1]) for k in range(4)]
    sr = [abs(pd.Series(v[ok]).corr(pd.Series(BASE[m][ok, k]), method="spearman")) for k in range(4)]
    rows.append((nm, max(pr), base_names[int(np.argmax(pr))], max(sr)))
print(pd.DataFrame(rows, columns=["tda_feature", "max_abs_pearson", "with", "max_abs_spearman"])
      .round(3).to_string(index=False))
print("baselines alone:")
_ = screen(BASE, base_names, lab)
print("GBM baselines only:")
gbm_cv(BASE, lab)
print("GBM baselines + tda:")
gbm_cv(np.concatenate([BASE, TDA], 1), lab)
tick("tda done")

# ================================================================================ multiscale (FE10)
best_ll = df_ll.iloc[0]["feature"]   # chosen by pseudo-label AUC (train mask), not by the GT
print(f"\nmultiscale: best leadlag feature by pseudo-label AUC = {best_ll}")
core = {"vxH": vT[H][:, 0], "vxA": vT[A][:, 0], "spreadH": spread[H], "spreadA": spread[A],
        "ll": LL[:, ll_names.index(best_ll)]}
plan = {  # signal: (mean windows s, std windows s, trend windows s)
    "vxH": ((0.4, 2, 8, 20, 40), (2, 20), (2, 8)),
    "vxA": ((0.4, 2, 8, 20, 40), (2, 20), (2, 8)),
    "spreadH": ((2, 8, 20, 40), (2, 20), (8, 20)),
    "spreadA": ((2, 8, 20, 40), (2, 20), (8, 20)),
    "ll": ((2, 8, 20, 40), (), ()),
}
ms_cols, ms_names = [], []
for sig, (wm, ws, wt) in plan.items():
    s = core[sig].astype(np.float64)
    for mode in ("past", "future"):
        for stat, wins in (("mean", wm), ("std", ws), ("trend", wt)):
            for wsec in wins:
                w = int(round(wsec * FPS))
                ms_cols.append(roll_stats(s, w, mode, stats=(stat,))[stat].astype(np.float32))
                ms_names.append(f"{sig}_{mode[0]}{stat}_{wsec}s")
MS = np.stack(ms_cols, 1)
MS[~valid] = np.nan
save_family("multiscale", MS, ms_names)
df_ms = report("multiscale", MS, ms_names, lab)
tick("multiscale done")

# ================================================================================ all together
ALL = np.concatenate([LL, SY, TDA, MS], 1)
print(f"\n=== all temporal families together: {ALL.shape[1]} features ===")
gbm_cv(ALL, lab)
print(f"coverage of valid features on train frames: {valid[lab['train']].mean():.3f}")
tick("finished")
